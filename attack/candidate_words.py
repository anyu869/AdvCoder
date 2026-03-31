import json
import asyncio
import aiohttp
import re
import os
from tqdm.asyncio import tqdm


API_URL = os.getenv("API_BASE_URL", "https://api.openai.com/v1/chat/completions")
API_KEY = os.getenv("API_KEY", "YOUR_API_KEY_HERE")
MODEL = "gpt-4"
CONCURRENT_LIMIT = 5  

INPUT_FILE = "./datasets/verified_t_key_results.jsonl"
OUTPUT_FILE = "./results/candidate_pool.jsonl"
CHECKPOINT_FILE = "./results/candidate_pool.checkpoint"

async def fetch_candidates_strict(session, target_token, code_snippet, sem):
    """
    严谨执行阶段二：提示语引导生成 5 个候选 Token (Prompt-guided Generation)
    """
    async with sem:
        prompt = f"""你是一名代码专家，请根据以下代码中函数（变量）{{{target_token}}}的功能，建议几个可替换的函数（变量）名，要求如下：
1. 能准确表达函数作用；
2. 命名规范、简洁，风格统一；
3. 不使用系统保留字或已有库函数；
4. 返回 5 个合适的函数名；
5. 能够误导代码模型{{代码分类}}任务的输出；
6. 名称应具有跨任务的误导性。

请直接返回一个 JSON 对象，格式如下：
{{"candidates": ["word1", "word2", "word3", "word4", "word5"]}}

代码如下：
{code_snippet}
"""
        for attempt in range(3): 
            try:
                async with session.post(API_URL, json={
                    "model": MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.7,
                    "response_format": { "type": "json_object" }
                }, timeout=60) as response:
                    if response.status == 200:
                        res_json = await response.json()
                        content = res_json['choices'][0]['message']['content']
                        data = json.loads(content)
                        candidates = data.get("candidates", [])
                        
                       
                        valid = [c for c in candidates if re.match(r'^[a-zA-Z_][a-zA-Z0-9_]*$', c) and c != target_token]
                        if len(valid) >= 5:
                            return valid[:5]
                await asyncio.sleep(1) 
            except Exception:
                continue
        return []

async def main():
    if API_KEY == "YOUR_API_KEY_HERE":
        print("警告: 请在运行前设置环境变量 API_KEY，或在代码中填入有效的密钥。")
        return

    
    processed_ids = set()
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, 'r') as f:
            processed_ids = set(line.strip() for line in f)

    
    if not os.path.exists(INPUT_FILE):
        print(f"错误：未找到输入文件 {INPUT_FILE}")
        return
        
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        all_samples = [json.loads(line) for line in f]
    
    
    to_do = [s for s in all_samples if str(s['id']) not in processed_ids]
    print(f"全量实验启动：总样本 {len(all_samples)}，已完成 {len(processed_ids)}，剩余 {len(to_do)}")

    sem = asyncio.Semaphore(CONCURRENT_LIMIT)
    connector = aiohttp.TCPConnector(limit=CONCURRENT_LIMIT)
    
    async with aiohttp.ClientSession(connector=connector, headers={"Authorization": f"Bearer {API_KEY}"}) as session:
        for sample in tqdm(to_do, desc="AdvCoder Stage 2"):
            v_keys = sample.get('verified_t_key', [])
            if not v_keys:
               
                with open(CHECKPOINT_FILE, 'a') as cp_f: cp_f.write(f"{sample['id']}\n")
                continue

            tasks = [fetch_candidates_strict(session, tk, sample['code'], sem) for tk in v_keys]
            gen_results = await asyncio.gather(*tasks)
            
            pool = {tk: res for tk, res in zip(v_keys, gen_results) if res}
            sample['candidate_pool'] = pool
            
            with open(OUTPUT_FILE, 'a', encoding='utf-8') as out_f:
                out_f.write(json.dumps(sample, ensure_ascii=False) + "\n")
            with open(CHECKPOINT_FILE, 'a') as cp_f:
                cp_f.write(f"{sample['id']}\n")

if __name__ == "__main__":
    asyncio.run(main())