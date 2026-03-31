# AIST5030 Project

## 1. Install dependencies

```bash
python -m pip install -r requirements.txt
python -m pip install bitsandbytes # CUDA only — not in requirements.txt
python -m pip install --upgrade --force-reinstall tree-sitter==0.24.0 tree-sitter-javascript==0.23.1 tree-sitter-go==0.23.1
```

The extra `tree-sitter` command above keeps CodeBLEU compatible for mixed-language test sets (especially JavaScript/Go).

## 2. Verify dataset schemas (optional but recommended)

```bash
python scripts/00_explore_datasets.py
```

## 3. Download and preprocess all data (~30 min for full datasets)

```bash
python scripts/01_prepare_data.py
```

## 4. Zero-shot baselines

```bash
python scripts/02_zero_shot_slm.py # All 4 SLMs
export CHATANYWHERE_API_KEY=<your_key>
python scripts/03_zero_shot_gpt.py # GPT upper bound
```

## 5. Fine-tune all combinations

```bash
python scripts/04_finetune.py --run_all
```

Or individually:

```bash
python scripts/04_finetune.py --model qwen25_coder_7b --method lora
```

## 6. Compute all metrics

```bash
python scripts/05_evaluate.py
```

## 7. Look at summary.csv → pick best model+method

```bash
python scripts/06_regression.py --mode zero_shot
python scripts/06_regression.py --mode finetuned --model <best> --checkpoint results/<method>/<best>/best_model
python scripts/07_generalization.py --model <best> --method <best_method> --experiment temporal
python scripts/07_generalization.py --model <best> --method <best_method> --experiment crosslingual
```

## 8. Generate all plots and tables

```bash
python scripts/08_analyze.py
```
