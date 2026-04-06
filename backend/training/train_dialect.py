import os
import sys
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.dataset_loader import load_dialect_dataset
from utils.preprocessing import preprocess_batch

def train():
    model_name = "ai4bharat/indic-bert"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # 3 classes: Telangana, Coastal Andhra, Rayalaseema
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=3)
    
    dataset = load_dialect_dataset()
    dataset = dataset.train_test_split(test_size=0.2)

    def tokenize_function(examples):
        clean_texts = preprocess_batch(examples["text"])
        return tokenizer(clean_texts, padding="max_length", truncation=True, max_length=128)

    tokenized_datasets = dataset.map(tokenize_function, batched=True)

    training_args = TrainingArguments(
        output_dir="../models/dialect_model",
        evaluation_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        num_train_epochs=3,
        save_strategy="epoch"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["test"],
    )

    print("Starting training for Dialect Classification...")
    # trainer.train()
    print("Training loop setup complete.")

if __name__ == "__main__":
    train()
