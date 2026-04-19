import os
import torch
import numpy as np
from collections import OrderedDict
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)
from peft import LoraConfig, get_peft_model, TaskType, get_peft_model_state_dict
import evaluate

MODEL_NAME = "google-bert/bert-base-uncased"
DATASET_NAME = "glue"
SUBSET_NAME = "sst2"
OUTPUT_DIR = "results/centralized"
LORA_R = 4
LORA_ALPHA = 16
LORA_DROPOUT = 0.1
LEARNING_RATE = 2e-4
BATCH_SIZE = 32
EPOCHS = 10
MAX_LENGTH = 128

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"


def get_parameters(model):
    state_dict = get_peft_model_state_dict(model)
    return [val.cpu().numpy() for _, val in state_dict.items()]


def set_parameters(model, parameters):
    params_dict = zip(get_peft_model_state_dict(model).keys(), parameters)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    model.load_state_dict(state_dict, strict=False)


def load_data(tokenizer):
    print(f"Loading dataset: {DATASET_NAME}/{SUBSET_NAME}")
    raw_datasets = load_dataset(DATASET_NAME, SUBSET_NAME)

    def tokenize_function(examples):
        return tokenizer(examples["sentence"], truncation=True, max_length=MAX_LENGTH)

    tokenized_datasets = raw_datasets.map(tokenize_function, batched=True)
    return tokenized_datasets


def create_model():
    print(f"Initializing model: {MODEL_NAME}")
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

    peft_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        inference_mode=False,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=["query", "value"],
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    return model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # 加载数据
    datasets = load_data(tokenizer)

    # 加载模型
    model = create_model().to(device)

    # 定义评估指标
    metric = evaluate.load("accuracy")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        return metric.compute(predictions=predictions, references=labels)

    # 训练参数
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=EPOCHS,
        weight_decay=0.01,
        logging_steps=50,
        load_best_model_at_end=True,
        push_to_hub=False,
        report_to="none"
    )

    # 初始化 Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=datasets["train"],
        eval_dataset=datasets["validation"],
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    # 开始微调
    print("--- Starting Centralized PEFT Fine-tuning ---")
    trainer.train()

    # 最终评估
    print("--- Evaluating ---")
    results = trainer.evaluate()
    print(f"Final Accuracy on SST-2: {results['eval_accuracy']:.4f}")

    # 保存适配器权重
    model.save_pretrained(os.path.join(OUTPUT_DIR, "final_adapter"))
    print(f"Model saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()