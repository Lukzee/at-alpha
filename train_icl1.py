import os
import json
import torch
import numpy as np
from datasets import Dataset
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import f1_score, precision_score, recall_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer

# Configuration
DATA_PATH = "dataset/atina_icl1_dataset_v2.jsonl"
MODEL_NAME = "sentence-transformers/paraphrase-MiniLM-L3-v2"
OUTPUT_DIR = "./icl1_model"
ONNX_DIR = "./icl1_model_onnx"

CLASSES = ["KNOWLEDGE", "COMMERCE", "ACTION", "ESCALATION", "CLARIFICATION", "GENERAL_CHAT"]

def load_data(filepath):
    texts = []
    labels = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip(): continue
            item = json.loads(line)
            texts.append(item['text'])
            labels.append(item['labels'])
    return texts, labels

def main():
    print("Loading data...")
    texts, raw_labels = load_data(DATA_PATH)
    
    # Multi-hot encoding
    print("Encoding labels...")
    mlb = MultiLabelBinarizer(classes=CLASSES)
    encoded_labels = mlb.fit_transform(raw_labels).astype(float)
    
    # Create HuggingFace Dataset
    ds = Dataset.from_dict({
        "text": texts,
        "labels": encoded_labels.tolist()
    })
    
    # Split dataset
    ds = ds.train_test_split(test_size=0.1, seed=42)
    
    print("Tokenizing data...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    def tokenize_function(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=128)
        
    tokenized_ds = ds.map(tokenize_function, batched=True)
    
    print("Initializing model...")
    # By setting problem_type, HF automatically uses BCEWithLogitsLoss
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, 
        num_labels=len(CLASSES),
        problem_type="multi_label_classification",
        id2label={i: label for i, label in enumerate(CLASSES)},
        label2id={label: i for i, label in enumerate(CLASSES)}
    )
    
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        # Apply sigmoid
        probs = 1 / (1 + np.exp(-logits))
        predictions = (probs > 0.5).astype(int)
        
        f1_micro = f1_score(labels, predictions, average="micro")
        f1_macro = f1_score(labels, predictions, average="macro")
        precision = precision_score(labels, predictions, average="micro")
        recall = recall_score(labels, predictions, average="micro")
        
        return {
            "f1_micro": f1_micro,
            "f1_macro": f1_macro,
            "precision_micro": precision,
            "recall_micro": recall
        }
        
    print("Setting up Trainer...")
    # Tailored for Dell Latitude 5590 — i7-8650U CPU training
    # torch installed as CPU-only build, which is fine for this 17MB model
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=3e-5,
        per_device_train_batch_size=16,
        gradient_accumulation_steps=4, # Effective batch size 64
        per_device_eval_batch_size=16,
        num_train_epochs=3,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        fp16=False,
        use_cpu=True,  # Explicit CPU training
        logging_steps=50,
        dataloader_num_workers=0,  # 0 for Windows compatibility
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_ds["train"],
        eval_dataset=tokenized_ds["test"],
        processing_class=tokenizer,
        compute_metrics=compute_metrics
    )
    
    print("Starting training...")
    trainer.train()
    
    print("Evaluating...")
    results = trainer.evaluate()
    print("Evaluation Results:", results)
    
    print("Saving PyTorch model...")
    trainer.save_model(OUTPUT_DIR)
    
    print("Exporting to ONNX...")
    # Export for deployment (Render/Transformers.js)
    # Using optimum-cli to avoid dependency conflicts in the training script
    print(f"To export to ONNX, run the following command in the terminal after training completes:")
    print(f"optimum-cli export onnx -m {OUTPUT_DIR} {ONNX_DIR}")
    
    print("Pipeline complete.")

if __name__ == "__main__":
    main()
