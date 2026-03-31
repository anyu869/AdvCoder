import os
import torch
import json
import numpy as np
import argparse
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tree_sitter import Language, Parser
from ctypes import cdll, c_void_p

def get_tree_sitter_parser(cpp_lib_path):
    lib = cdll.LoadLibrary(cpp_lib_path)
    try:
        cpp_func = lib.tree_sitter_cpp
        cpp_func.restype = c_void_p
        cpp_language = Language(cpp_func()) 
    except AttributeError:
        cpp_func = lib.tree_sitter_cpp_external_scanner_serialize 
        cpp_func.restype = c_void_p
        cpp_language = Language(cpp_func())

    parser = Parser(cpp_language)
    return parser, cpp_language

class AdvCoderIdentifier:
    def __init__(self, model_path, parser, cpp_language, device):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)
        self.model.eval()
        self.parser = parser
        self.cpp_language = cpp_language
        self.device = device

    def get_candidates(self, code):
        tree = self.parser.parse(bytes(code, "utf8"))
        query = self.cpp_language.query("(identifier) @id")
        captures = query.captures(tree.root_node)
        
        reserved = {"main", "printf", "scanf", "cin", "cout", "endl", "include", "std", "return", "if", "else", "for", "while"}
        candidates = []
        seen = set()
        
        for node, _ in captures:
            name = code[node.start_byte:node.end_byte]
            if name not in reserved and name not in seen:
                candidates.append({"name": name, "start": node.start_byte, "end": node.end_byte})
                seen.add(name)
        return candidates

    def identify(self, code, target_idx, k=5):
        candidates = self.get_candidates(code)
        if not candidates: 
            return []

        inputs = self.tokenizer(code, return_tensors="pt", truncation=True, max_length=512).to(self.device)
        with torch.no_grad():
            orig_probs = torch.softmax(self.model(**inputs).logits, dim=-1)
            orig_conf = orig_probs[0][target_idx].item()

        scores = []
        for cand in candidates:
            masked_code = code.replace(cand['name'], self.tokenizer.mask_token)
            
            inputs_m = self.tokenizer(masked_code, return_tensors="pt", truncation=True, max_length=512).to(self.device)
            with torch.no_grad():
                new_probs = torch.softmax(self.model(**inputs_m).logits, dim=-1)
                new_conf = new_probs[0][target_idx].item()
            
            scores.append(abs(orig_conf - new_conf))

        top_indices = np.argsort(scores)[::-1][:k]
        return [candidates[i]['name'] for i in top_indices]

def run_stage_one(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parser, cpp_language = get_tree_sitter_parser(args.cpp_lib_path)
    identifier = AdvCoderIdentifier(args.model_path, parser, cpp_language, device)
    
    key_token_results = []
    
    with open(args.input_file, 'r', encoding='utf-8') as f:
        samples = [json.loads(line) for line in f]

    for s in tqdm(samples):
        t_key = identifier.identify(s['code'], s['pred_idx'], k=args.k)
        key_token_results.append({
            "id": s['id'],
            "pred_idx": s['pred_idx'],
            "t_key": t_key,
            "code": s['code']
        })

    with open(args.output_file, 'w', encoding='utf-8') as f:
        for r in key_token_results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="microsoft/codebert-base")
    parser.add_argument("--cpp_lib_path", type=str, default="build/my-languages.so")
    parser.add_argument("--input_file", type=str, default="./datasets/correct_samples.jsonl")
    parser.add_argument("--output_file", type=str, default="./datasets/t_key_results.jsonl")
    parser.add_argument("--k", type=int, default=5)
    
    args = parser.parse_args()
    run_stage_one(args)