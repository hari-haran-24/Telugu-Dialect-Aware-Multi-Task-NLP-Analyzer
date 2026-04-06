import os
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import DatasetDict
import sys

# Add parent dir to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.dataset_loader import load_topic_dataset
from utils.preprocessing import preprocess_batch

def train():
    model_name = "ai4bharat/indic-bert"
    print(f"Loading tokenizer and model {model_name}...")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # 8 labels for Topic Classification
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=8)
    
    dataset = load_topic_dataset()
    
    # Train/Validation split
    if 'train' not in dataset:
        dataset = dataset.train_test_split(test_size=0.2)
    else:
        dataset = DatasetDict({'train': dataset['train'], 'test': dataset['test'] if 'test' in dataset else dataset['train'].train_test_split(test_size=0.2)['test']})

    def tokenize_function(examples):
        clean_texts = preprocess_batch(examples["text"])
        return tokenizer(clean_texts, padding="max_length", truncation=True, max_length=128)

    tokenized_datasets = dataset.map(tokenize_function, batched=True)

    training_args = TrainingArguments(
        output_dir="../models/topic_model",
        evaluation_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=3,
        weight_decay=0.01,
        save_strategy="epoch"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["test"],
    )

    print("Starting training for Topic Classification...")
    # trainer.train()
    
    print("Saving model...")
    # model.save_pretrained("../models/topic_model")
    # tokenizer.save_pretrained("../models/topic_model")
    print("Training loop setup complete. Uncomment trainer.train() to actually run training locally.")

if __name__ == "__main__":
    train()
