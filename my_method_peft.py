import os
import json
import torch
import flwr as fl
import evaluate
from collections import OrderedDict
from tqdm import tqdm
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding, logging
from peft import LoraConfig, get_peft_model, TaskType, get_peft_model_state_dict, set_peft_model_state_dict

logging.set_verbosity_error()
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

MODEL_NAME = "google-bert/bert-base-uncased"
LORA_R = 4  # 运行消融实验时修改为 4, 8, 16
LORA_ALPHA = 16
NUM_CLIENTS = 2
NUM_ROUNDS = 10
LOCAL_EPOCHS = 1
MU = 0  # FedProx 正则化系数
LEARNING_RATE = 2e-4


def partition_data_non_iid():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    raw_dataset = load_dataset("glue", "sst2")

    # 获取两类数据的索引
    train_ds = raw_dataset["train"]
    idx0 = [i for i, x in enumerate(train_ds["label"]) if x == 0]
    idx1 = [i for i, x in enumerate(train_ds["label"]) if x == 1]

    # 模拟 Non-IID：Client 0 拿 90% 的 Label 0 和 10% 的 Label 1, Client 1 拿剩下的
    split0_size0 = int(len(idx0) * 0.9)
    split0_size1 = int(len(idx1) * 0.1)

    indices_client0 = idx0[:split0_size0] + idx1[:split0_size1]
    indices_client1 = idx0[split0_size0:] + idx1[split0_size1:]

    ds0 = train_ds.select(indices_client0).shuffle(seed=42)
    ds1 = train_ds.select(indices_client1).shuffle(seed=42)

    def tokenize_fn(ex):
        return tokenizer(ex["sentence"], truncation=True, max_length=128)

    client_datasets = [
        ds.map(tokenize_fn, batched=True, remove_columns=["sentence", "idx"])
        for ds in [ds0, ds1]
    ]
    val_set = raw_dataset["validation"].map(tokenize_fn, batched=True, remove_columns=["sentence", "idx"])
    return client_datasets, val_set, tokenizer


class FedProxClient(fl.client.NumPyClient):
    def __init__(self, model, train_dataset, eval_dataset, tokenizer):
        self.model = model
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.tokenizer = tokenizer
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.metric = evaluate.load("accuracy")

    def get_parameters(self, config):
        state_dict = get_peft_model_state_dict(self.model)
        return [val.cpu().numpy() for _, val in state_dict.items()]

    def fit(self, parameters, config):
        # 保存全局参数副本
        global_params = [torch.tensor(p).to(self.device) for p in parameters]

        # 更新本地模型
        params_dict = zip(get_peft_model_state_dict(self.model).keys(), parameters)
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
        set_peft_model_state_dict(self.model, state_dict)

        train_loader = DataLoader(self.train_dataset, batch_size=32, shuffle=True,
                                  collate_fn=DataCollatorWithPadding(self.tokenizer))
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=LEARNING_RATE)

        self.model.train()
        for epoch in range(LOCAL_EPOCHS):
            pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}", leave=False)
            for batch in pbar:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                outputs = self.model(**batch)

                # FedProx
                prox_loss = 0.0
                curr_params = [p for p in self.model.parameters() if p.requires_grad]
                for cp, gp in zip(curr_params, global_params):
                    prox_loss += (cp - gp).pow(2).sum()

                loss = outputs.loss + (MU / 2) * prox_loss
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
                pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        return self.get_parameters(config={}), len(self.train_dataset), {}

    def evaluate(self, parameters, config):
        params_dict = zip(get_peft_model_state_dict(self.model).keys(), parameters)
        set_peft_model_state_dict(self.model, OrderedDict({k: torch.tensor(v) for k, v in params_dict}))

        eval_loader = DataLoader(self.eval_dataset, batch_size=32, collate_fn=DataCollatorWithPadding(self.tokenizer))
        self.model.eval()
        all_preds, all_labels = [], []
        for batch in eval_loader:
            batch = {k: v.to(self.device) for k, v in batch.items()}
            with torch.no_grad():
                outputs = self.model(**batch)
            all_preds.extend(torch.argmax(outputs.logits, dim=-1).cpu().numpy())
            all_labels.extend(batch["labels"].cpu().numpy())

        acc = self.metric.compute(predictions=all_preds, references=all_labels)["accuracy"]
        return 0.0, len(self.eval_dataset), {"accuracy": float(acc)}


def main():
    clients_ds, val_ds, tokenizer = partition_data_non_iid()

    def client_fn(cid):
        base_model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
        peft_config = LoraConfig(task_type=TaskType.SEQ_CLS, r=LORA_R, lora_alpha=16, target_modules=["query", "value"])
        model = get_peft_model(base_model, peft_config).to("cuda")
        return FedProxClient(model, clients_ds[int(cid)], val_ds, tokenizer).to_client()

    def weighted_average(metrics):
        accuracies = [m["accuracy"] for _, m in metrics]
        examples = [n for n, _ in metrics]
        return {"accuracy": sum(acc * n for acc, n in zip(accuracies, examples)) / sum(examples)}

    print(f"Starting FedProx (r={LORA_R}, mu={MU}) in Non-IID scenario...")
    history = fl.simulation.start_simulation(
        client_fn=client_fn, num_clients=NUM_CLIENTS, config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
        strategy=fl.server.strategy.FedAvg(evaluate_metrics_aggregation_fn=weighted_average),
        client_resources={"num_gpus": 0.4}
    )

    # 保存日志
    os.makedirs("logs", exist_ok=True)
    log_name = f"logs/my_method_results_mu_{MU}_lora_r_{LORA_R}.json"
    log_data = {
        "rounds": [r for r, _ in history.metrics_distributed["accuracy"]],
        "accuracy": [acc for _, acc in history.metrics_distributed["accuracy"]],
        "mu": MU,
        "rank": LORA_R
    }
    with open(log_name, "w") as f:
        json.dump(log_data, f, indent=4)

    # 保存通用的 my_method_results.json
    if MU == 0.02 and LORA_R == 4:
        with open("logs/my_method_results.json", "w") as f:
            json.dump(log_data, f, indent=4)

    print(f"Results saved to {log_name}")


if __name__ == "__main__":
    main()