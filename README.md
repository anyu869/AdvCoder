# AdvCoder: Genetic Algorithm Based Black-box Adversarial Attack on Pre-trained Code Models

AdvCoder is a black-box adversarial framework designed to expose semantic vulnerabilities in pre-trained code models through prompt-guided semantic camouflage and genetic algorithm optimization.

## 🔒 Double-Blind Review Notice

To strictly comply with double-blind review policies, we do not include full raw datasets (e.g., POJ-104) or massive pre-trained model checkpoints in this repository. 
A sampled **toy dataset** (`.jsonl` files) is provided in the `./datasets` folder for quick verification and execution.

---

## 🛠️ Important Setup Steps

**1. Install Python Dependencies**
```bash
pip install -r requirements.txt
```
**2. Build the Tree-sitter Parser**
Before running any attack scripts, you must compile the C++ parser library for your specific operating system to avoid `OSError`:
```bash
python build_parser.py
```
## 🚀 Quick Start Pipeline

### Data Preparation & Target Model Fine-tuning
If you wish to process the raw datasets and fine-tune the target code models from scratch:
```bash
python ./datasets/preprocess.py
CUDA_VISIBLE_DEVICES="0" python fine-tuning.py --model_name "microsoft/codebert-base" --num_labels 104
```
### Run the following scripts sequentially to perform the adversarial attack. 

Note: For security reasons, please inject your API credentials via environment variables before running the candidate generation script.
```bash
# 1. Recognition of Key Tokens
CUDA_VISIBLE_DEVICES="0" python identify_key.py --input_file "./datasets/correct_samples.jsonl" --k 5

# 2. Prompt-guided Generation (Set your API key here)
export API_KEY="your_api_key_here"
export API_BASE_URL="your_api_base_url"
python candidate_words.py

# 3. GA-based Optimization Search
CUDA_VISIBLE_DEVICES="0" python GA.py --model_path "microsoft/codebert-base" --input_file "./results/candidate_pool_final.jsonl"
```
