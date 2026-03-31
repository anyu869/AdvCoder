import json
import asyncio
import aiohttp
import re
import os
from tqdm.asyncio import tqdm

API_URL = os.getenv("API_BASE_URL", "https://api.openai.com/v1/chat/completions")
API_KEY = os.getenv("API_KEY", "YOUR_API_KEY_HERE")
CHEAP_MODEL = "gpt" 
CONCURRENT_LIMIT = 5        

VERIFIED_FILE = "./datasets/verified_t_key_results.jsonl"
CURRENT_RESULT_FILE = "./results/candidate_pool.jsonl"    
FINAL_OUTPUT_FILE = "./results/candidate_pool_final.jsonl"

async def fetch_repair(session, target_token, code_snippet, sem):
    async with sem:
        prompt = f"""You are a code expert. Based on the functionality of the function (variable) {{{target_token}}} in the code below, please suggest several alternative names according to the following requirements:
1. Accurately express the function's purpose;
2. Naming should be standardized, concise, and maintain a consistent style;
3. Do not use system reserved words or existing library functions;
4. Return 5 suitable function names;
5. Be able to mislead the output of code models in code classification tasks;
6. The names should maintain this misleading property across different tasks.

Please return a JSON object directly, in the following format:
{{"candidates": ["word1", "word2", "word3", "word4", "word5"]}}

Code:
{code_snippet}"""
        
        payload = {
            "model": CHEAP_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.8,
            "response_format": { "type": "json_object" }
        }
        try:
            async with session.post(API_URL, json=payload, timeout=40) as response:
                if response.status == 200:
                    res_json = await response.json()
                    content = res_json['choices'][0]['message']['content']
                    data = json.loads(content)
                    candidates = data.get("candidates", [])
                    return [c for c in candidates if re.match(r'^[a-zA-Z_][a-zA-Z0-9_]*$', c) and c != target_token][:5]
        except: 
            pass
        return []

async def main():
    if API_KEY == "YOUR_API_KEY_HERE":
        print("Warning: API_KEY is not set.")
        return

    success_map = {}
    if os.path.exists(CURRENT_RESULT_FILE):
        with open(CURRENT_RESULT_FILE, 'r', encoding='utf-8') as f:
            for line in f:
                item = json.loads(line)
                if item.get('candidate_pool'):
                    success_map[str(item['id'])] = item

    to_do = []
    final_collection = []
    if os.path.exists(VERIFIED_FILE):
        with open(VERIFIED_FILE, 'r', encoding='utf-8') as f:
            for line in f:
                item = json.loads(line)
                sid = str(item['id'])
                v_keys = item.get('verified_t_key', [])
                
                if sid in success_map:
                    final_collection.append(success_map[sid])
                elif v_keys: 
                    to_do.append(item)
                else: 
                    item['candidate_pool'] = {}
                    final_collection.append(item)

    print(f"Total: 12000, Completed: {len(success_map)}, Pending: {len(to_do)}")

    sem = asyncio.Semaphore(CONCURRENT_LIMIT)
    async with aiohttp.ClientSession(headers={"Authorization": f"Bearer {API_KEY}"}) as session:
        for sample in tqdm(to_do, desc="Completing"):
            c_pool = {}
            tasks = [fetch_repair(session, tk, sample['code'], sem) for tk in sample['verified_t_key']]
            results = await asyncio.gather(*tasks)
            for tk, res in zip(sample['verified_t_key'], results):
                if res: 
                    c_pool[tk] = res
            
            sample['candidate_pool'] = c_pool
            final_collection.append(sample)

    final_collection.sort(key=lambda x: int(x['id']))
    with open(FINAL_OUTPUT_FILE, 'w', encoding='utf-8') as f:
        for s in final_collection:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
            
    print(f"Data ready: {FINAL_OUTPUT_FILE}")

if __name__ == "__main__":
    asyncio.run(main())