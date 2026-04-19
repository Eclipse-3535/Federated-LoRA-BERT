import os
import json
import torch
import flwr as fl
import numpy as np
import evaluate
from collections import OrderedDict
from tqdm import tqdm
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    logging
)
from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
    get_peft_model_state_dict,
    set_peft_model_state_dict
)

logging.set_verbosity_error()
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

MODEL_NAME = "google-bert/bert-base-uncased"
LORA_R = 4
LORA_ALPHA = 16
NUM_CLIENTS = 2
NUM_ROUNDS = 10
LOCAL_EPOCHS = 1
BATCH_SIZE = 32
LEARNING_RATE = 2e-4


def get_parameters(model):
    state_dict = get_peft_model_state_dict(model)
    return [val.cpu().numpy() for _, val in state_dict.items()]


def set_parameters(model, parameters):
    params_dict = zip(get_peft_model_state_dict(model).keys(), parameters)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    set_peft_model_state_dict(model, state_dict)


def weighted_average(metrics):
    accuracies = [m["accuracy"] for _, m in metrics]
    examples = [n for n, _ in metrics]

    weighted_acc = sum(acc * n for acc, n in zip(accuracies, examples)) / sum(examples)
    return {"accuracy": weighted_acc}


class SST2Client(fl.client.NumPyClient):
    def __init__(self, model, train_dataset, eval_dataset, tokenizer):
        self.model = model
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.tokenizer = tokenizer
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.metric = evaluate.load("accuracy")

    def get_parameters(self, config):
        return get_parameters(self.model)

    def fit(self, parameters, config):
        set_parameters(self.model, parameters)

        train_loader = DataLoader(
            self.train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            collate_fn=DataCollatorWithPadding(self.tokenizer)
        )

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=LEARNING_RATE)
        self.model.train()

        # 添加本地进度条
        pbar = tqdm(train_loader, desc=f"Training", leave=False)
        for epoch in range(LOCAL_EPOCHS):
            for batch in pbar:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                outputs = self.model(**batch)
                loss = outputs.loss
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
                pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        torch.cuda.empty_cache()
        return self.get_parameters(config={}), len(self.train_dataset), {}

    def evaluate(self, parameters, config):
        set_parameters(self.model, parameters)
        eval_loader = DataLoader(
            self.eval_dataset,
            batch_size=BATCH_SIZE,
            collate_fn=DataCollatorWithPadding(self.tokenizer)
        )
        self.model.eval()
        all_preds = []
        all_labels = []

        for batch in eval_loader:
            batch = {k: v.to(self.device) for k, v in batch.items()}
            with torch.no_grad():
                outputs = self.model(**batch)
            preds = torch.argmax(outputs.logits, dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch["labels"].cpu().numpy())

        acc = self.metric.compute(predictions=all_preds, references=all_labels)["accuracy"]
        return 0.0, len(self.eval_dataset), {"accuracy": float(acc)}


def partition_data():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    print("Loading and tokenizing dataset...")
    raw_dataset = load_dataset("glue", "sst2")

    def tokenize_fn(ex):
        return tokenizer(ex["sentence"], truncation=True, max_length=128)

    # remove_columns 必须删掉非张量列，防止 DataLoader 报错
    tokenized_dataset = raw_dataset.map(
        tokenize_fn,
        batched=True,
        remove_columns=["sentence", "idx"]
    )

    client_datasets = []
    for i in range(NUM_CLIENTS):
        ds = tokenized_dataset["train"].shard(num_shards=NUM_CLIENTS, index=i)
        client_datasets.append(ds)

    return client_datasets, tokenized_dataset["validation"], tokenizer


def main():
    # 划分数据
    client_train_sets, eval_set, tokenizer = partition_data()

    # 定义实例化客户端的函数
    def client_fn(cid: str):
        base_model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
        peft_config = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=LORA_R, lora_alpha=LORA_ALPHA,
            target_modules=["query", "value"]
        )
        model = get_peft_model(base_model, peft_config).to("cuda")
        # 将 NumPyClient 转为新版 Client 对象
        return SST2Client(model, client_train_sets[int(cid)], eval_set, tokenizer).to_client()

    # 启动模拟
    print(f"Starting Federated Learning with {NUM_CLIENTS} clients...")

    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=NUM_CLIENTS,
        config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
        strategy=fl.server.strategy.FedAvg(
            evaluate_metrics_aggregation_fn=weighted_average,  # 关键：显示聚合准确率
        ),
        client_resources={
            "num_cpus": 2,
            "num_gpus": 0.4  # 每个客户端占用 40% 显存
        },
        ray_init_args={
            "ignore_reinit_error": True,
            "num_cpus": 4,
            "include_dashboard": False,
        }
    )

    # 保存日志数据
    if "accuracy" in history.metrics_distributed:
        acc_history = history.metrics_distributed["accuracy"]
        log_data = {
            "rounds": [r for r, _ in acc_history],
            "accuracy": [acc for _, acc in acc_history]
        }

        os.makedirs("logs", exist_ok=True)
        with open("logs/fedavg_lora_results.json", "w") as f:
            json.dump(log_data, f, indent=4)

        print("\n" + "=" * 30)
        print("EXPERIMENTAL SUMMARY")
        print("=" * 30)
        for round_idx, acc in acc_history:
            print(f"Round {round_idx}: Global Accuracy = {acc:.4f}")
        print(f"Log saved to logs/fedavg_lora_results.json")
    else:
        print("Warning: No accuracy metrics found in history.")


if __name__ == "__main__":
    main()