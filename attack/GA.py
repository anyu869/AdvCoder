import json
import torch
import random
import numpy as np
import re
import argparse
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

POP_SIZE = 20
MAX_ITER = 100
MUT_PROB = 0.1
STAGNANT_LIMIT = 5
EARLY_STOP = 10

ALPHA = 0.7
BETA = 0.3

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_bleu(orig_code, adv_code):
    ref = [orig_code.split()]
    hyp = adv_code.split()
    return sentence_bleu(ref, hyp, smoothing_function=SmoothingFunction().method1)

def apply_transformation(code, verified_keys, candidate_pool, individual):
    transformed_code = code
    for idx, gene in enumerate(individual):
        if gene == 0:
            continue
        token_to_replace = verified_keys[idx]
        replacement = candidate_pool[token_to_replace][gene - 1]
        transformed_code = re.sub(r'\b' + re.escape(token_to_replace) + r'\b', replacement, transformed_code)
    return transformed_code

class AdvCoderGA:
    def __init__(self, sample, model, tokenizer):
        self.sample = sample
        self.model = model
        self.tokenizer = tokenizer
        self.orig_code = sample['code']
        self.target_idx = sample['pred_idx']
        self.v_keys = sample['verified_t_key']
        self.pool = sample['candidate_pool']
        self.k = len(self.v_keys)
        self.query_count = 0
        self.success_set = []
        self.orig_prob, _ = self._get_confidence(self.orig_code)

    def _get_confidence(self, code_text):
        inputs = self.tokenizer(code_text, return_tensors="pt", truncation=True, max_length=512).to(DEVICE)
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)[0]
            return probs[self.target_idx].item(), torch.argmax(probs).item()

    def get_fitness(self, individual):
        adv_code = apply_transformation(self.orig_code, self.v_keys, self.pool, individual)
        self.query_count += 1
        p_adv, pred_label = self._get_confidence(adv_code)
        delta_p = self.orig_prob - p_adv
        bleu_score = get_bleu(self.orig_code, adv_code)
        
        if pred_label != self.target_idx:
            self.success_set.append((individual, bleu_score, adv_code))
            return bleu_score
            
        return ALPHA * delta_p + BETA * bleu_score

    def attack(self):
        if not self.v_keys or not self.pool:
            return None, 0, 0

        population = []
        for _ in range(POP_SIZE):
            ind = [random.randint(0, len(self.pool[tk])) for tk in self.v_keys]
            population.append(ind)

        best_fitness_history = []
        current_mut_prob = MUT_PROB

        for gen in range(MAX_ITER):
            fitnesses = [self.get_fitness(ind) for ind in population]
            max_fit = max(fitnesses)
            best_fitness_history.append(max_fit)
            
            if len(best_fitness_history) > EARLY_STOP:
                if max_fit <= best_fitness_history[-EARLY_STOP]:
                    break  

            if len(best_fitness_history) > STAGNANT_LIMIT:
                if max_fit <= best_fitness_history[-STAGNANT_LIMIT]:
                    current_mut_prob = 0.2
                else:
                    current_mut_prob = MUT_PROB

            new_pop = []
            for _ in range(POP_SIZE):
                cand1, cand2 = random.sample(list(zip(population, fitnesses)), 2)
                new_pop.append(cand1[0] if cand1[1] > cand2[1] else cand2[0])

            for i in range(0, POP_SIZE, 2):
                if i+1 < POP_SIZE:
                    cross_point = random.randint(0, self.k)
                    new_pop[i][cross_point:], new_pop[i+1][cross_point:] = \
                        new_pop[i+1][cross_point:], new_pop[i][cross_point:]

            for ind in new_pop:
                for gene_idx in range(self.k):
                    if random.random() < current_mut_prob:
                        tk = self.v_keys[gene_idx]
                        ind[gene_idx] = random.randint(0, len(self.pool[tk]))

            population = new_pop

        if self.success_set:
            self.success_set.sort(key=lambda x: x[1], reverse=True)
            return self.success_set[0], self.query_count, 1
        
        return None, self.query_count, 0

def run_experiment(args):
    print(f"Loading Model: {args.model_path} onto {DEVICE}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_path).to(DEVICE)
    model.eval()

    total_samples = 0
    success_count = 0
    total_queries = 0
    all_bleu = []
    
    with open(args.input_file, 'r', encoding='utf-8') as f:
        data = [json.loads(line) for line in f]

    print(f"Starting AdvCoder Genetic Algorithm optimization search...")
    for sample in tqdm(data, desc="GA Attacking"):
        if not sample.get('verified_t_key') or not sample.get('candidate_pool'):
            continue
            
        total_samples += 1
        ga = AdvCoderGA(sample, model, tokenizer)
        result, queries, is_success = ga.attack()
        
        total_queries += queries
        if is_success:
            success_count += 1
            all_bleu.append(result[1])

    print("\n" + "="*40)
    print(f"AdvCoder Attack Experiment Results Summary:")
    print(f"Total Valid Test Samples: {total_samples}")
    asr = (success_count / total_samples * 100) if total_samples > 0 else 0
    print(f"Attack Success Rate (ASR): {asr:.2f}%") 
    avg_bleu = np.mean(all_bleu) if all_bleu else 0
    print(f"Average Semantic Preservation (BLEU): {avg_bleu:.4f}")
    avg_queries = (total_queries / total_samples) if total_samples > 0 else 0
    print(f"Average Query Overhead (Queries): {avg_queries:.2f}")
    print("="*40)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AdvCoder: Genetic Algorithm based Attack")
    parser.add_argument("--model_path", type=str, default="microsoft/codebert-base")
    parser.add_argument("--input_file", type=str, default="./results/candidate_pool_final.jsonl")
    
    args = parser.parse_args()
    run_experiment(args)