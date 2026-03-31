import os
import json
from tqdm import tqdm

def files(path):
    g = os.walk(path) 
    file_list_all = []
    for path, dir_list, file_list in g:  
        for file_name in file_list:  
            if file_name.endswith('.txt') or file_name.endswith('.cpp'):
                file_list_all.append(os.path.join(path, file_name))
    return file_list_all

DATA_ROOT = "ProgramData" 
cont = 0

with open("train.jsonl", 'w', encoding='utf-8') as f:
    for i in tqdm(range(1, 65), desc="Processing Train"):
        folder = os.path.join(DATA_ROOT, str(i))
        if not os.path.exists(folder): 
            continue
        items = files(folder)
        for item in items:
            js = {
                'label': i - 1, 
                'index': str(cont),
                'code': open(item, encoding='latin-1').read()
            }
            f.write(json.dumps(js) + '\n')
            cont += 1

with open("valid.jsonl", 'w', encoding='utf-8') as f:
    for i in tqdm(range(65, 81), desc="Processing Valid"):
        folder = os.path.join(DATA_ROOT, str(i))
        if not os.path.exists(folder): 
            continue
        items = files(folder)
        for item in items:
            js = {
                'label': i - 1,
                'index': str(cont),
                'code': open(item, encoding='latin-1').read()
            }
            f.write(json.dumps(js) + '\n')
            cont += 1
            
with open("test.jsonl", 'w', encoding='utf-8') as f:
    for i in tqdm(range(81, 105), desc="Processing Test"):
        folder = os.path.join(DATA_ROOT, str(i))
        if not os.path.exists(folder): 
            continue
        items = files(folder)
        for item in items:
            js = {
                'label': i - 1,
                'index': str(cont),
                'code': open(item, encoding='latin-1').read()
            }
            f.write(json.dumps(js) + '\n')
            cont += 1

print(f"Preprocessing completed. Generated {cont} valid samples.")