import os
import torch
import numpy as np
import evaluate
import argparse
from datasets import load_dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    TrainingArguments, 
    Trainer,
    DataCollatorWithPadding
)

def train(args):
    if not torch.cuda.is_available():
        print("Error: CUDA is not available.")
        return
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")

    output_dir = os.path.join(args.output_dir, args.model_name.split('/')[-1])
    
    print(f"Loading model: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, 
        num_labels=args.num_labels
    )

    print("Loading dataset...")
    dataset = load_dataset('json', data_files={
        'train': os.path.join(args.dataset_dir, 'train.jsonl'),
        'validation': os.path.join(args.dataset_dir, 'valid.jsonl'),
        'test': os.path.join(args.dataset_dir, 'test.jsonl')
    })

    def tokenize_function(examples):
        return tokenizer(examples["code"], truncation=True, padding="max_length", max_length=512)

    print("Tokenizing datasets...")
    tokenized_datasets = dataset.map(tokenize_function, batched=True)

    metric = evaluate.load("accuracy")
    
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        return metric.compute(predictions=predictions, references=labels)

    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=32,
        learning_rate=2e-5,
        num_train_epochs=10,
        logging_steps=100,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        fp16=True,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        save_total_limit=2,
        report_to="none",
        local_rank=-1,
        no_cuda=False
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    print("Starting training...")
    trainer.train()

    print("Training complete. Saving best model and evaluating on test set...")
    trainer.save_model(os.path.join(output_dir, "best_model"))
    
    test_results = trainer.evaluate(tokenized_datasets["test"])
    print(f"Final Test Accuracy: {test_results['eval_accuracy']:.2%}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="microsoft/codebert-base")
    parser.add_argument("--dataset_dir", type=str, default="./datasets")
    parser.add_argument("--output_dir", type=str, default="./checkpoints")
    parser.add_argument("--num_labels", type=int, default=104)
    
    args = parser.parse_args()
    train(args)