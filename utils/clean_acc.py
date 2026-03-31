import torch
import json
import os
import argparse
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification

def fix_and_run_inference(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("Reconstructing label mapping...")
    all_labels = set()
    with open(args.train_data_path, 'r', encoding='utf-8') as f:
        for line in f:
            all_labels.add(json.loads(line)['label'])
    
    sorted_labels = sorted(list(all_labels))
    label2id = {str(label): i for i, label in enumerate(sorted_labels)}
    id2label = {i: str(label) for i, label in enumerate(sorted_labels)}
    
    print(f"Loading model from: {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_path).to(device)
    model.eval()

    correct = 0
    total = 0
    results = []

    print("Starting inference with reconstructed mapping...")
    with open(args.test_data_path, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="Inferencing"):
            data = json.loads(line)
            raw_true_label = str(data['label'])

            inputs = tokenizer(data['code'], return_tensors="pt", truncation=True, padding="max_length", max_length=512).to(device)
            
            with torch.no_grad():
                logits = model(**inputs).logits
                pred_idx = torch.argmax(logits, dim=-1).item()
               
                predicted_label = id2label[pred_idx]
                confidence = torch.softmax(logits, dim=-1)[0][pred_idx].item()

            if predicted_label == raw_true_label:
                correct += 1
                results.append({
                    "id": data.get('index', total),
                    "label": data['label'],
                    "pred_idx": pred_idx,
                    "confidence": confidence,
                    "code": data['code']
                })
            total += 1

    accuracy = correct / total if total > 0 else 0
    print(f"\nFinal Test Accuracy: {accuracy:.2%}")
    
    if correct > 0:
        with open(args.output_path, 'w', encoding='utf-8') as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Saved {len(results)} correct samples to {args.output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inference and extract correctly classified samples.")
    parser.add_argument("--model_path", type=str, default="./checkpoints/codebert-base/best_model")
    parser.add_argument("--train_data_path", type=str, default="./datasets/train.jsonl")
    parser.add_argument("--test_data_path", type=str, default="./datasets/test.jsonl")
    parser.add_argument("--output_path", type=str, default="./datasets/correct_samples.jsonl")
    
    args = parser.parse_args()
    fix_and_run_inference(args)