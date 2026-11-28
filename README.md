# Generative AI Applications — Financial Answer Generation with T5

Project 5: a Transformer-based text generation system. A `t5-small` encoder–decoder model is fine-tuned with PyTorch and Hugging Face Transformers to generate short answers (e.g. `380`, `14.6%`, `yes`) to questions about annual-report excerpts (text + tables).

## Files

| File | Description |
|---|---|
| `generative_model.ipynb` | Full notebook: task definition, data inspection, model, training, generation, evaluation, ethics, summary (outputs included) |
| `requirements.txt` | Python dependencies, frozen from the project `.venv` |
| `checkpoints/t5_finqa/` | Fine-tuned weights and training history, created by the notebook (git-ignored, ~233 MB) |
| `module_summary.pdf` | Generative AI Analysis and Ethics Report (overview, dataset, model, evaluation, ethics, limitations, references) |

## Dataset

[`hellotayssir/FinQA_finetung_datset`](https://huggingface.co/datasets/hellotayssir/FinQA_finetung_datset) on the Hugging Face Hub: a cleaned version of **FinQA** (Chen et al., EMNLP 2021), with human-expert questions and answers over public S&P 500 earnings reports. 6,251 train / 1,147 test rows with columns `context`, `question`, `answer`. It is downloaded automatically by `datasets.load_dataset(...)` when the notebook runs; no account or token is needed. The Hub card lists no licence, so the data is used for coursework only and is not redistributed.

## Setup

Python 3.11 is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Open `generative_model.ipynb` in VS Code or JupyterLab and select the `.venv` kernel.

## Running the notebook

* **Run all cells** from the top. If `checkpoints/t5_finqa/` exists, the training cell loads the saved weights and history instead of training (about 3 minutes for the rest of the notebook on CPU).
* To **retrain from scratch**, delete `checkpoints/` or set `RETRAIN = True` in the training cell. Training takes about 52 minutes on an Apple M1 CPU (3 epochs, batch size 8, 256-token inputs).
* The code uses CUDA if available, otherwise CPU. MPS is intentionally avoided because T5 crashed in the MPS backend on the development machine (macOS 14.4).
* The first run needs internet access to download the dataset and the `google-t5/t5-small` weights.

## Method in brief

1. **Preprocessing:** drop empty answers; place the question first, then keep the report lines (table rows / sentences) most relevant to it (IDF-weighted word overlap) within a 256-token budget; split validation off by report excerpt to avoid leakage.
2. **Model:** `t5-small` (60.5M parameters), cross-entropy loss with teacher forcing, AdamW (lr 3e-4) with warm-up and linear decay, gradient clipping, fp32.
3. **Generation:** beam search (4 beams) for evaluation; temperature/top-k sampling for illustration.
4. **Evaluation:** exact match, numeric match (±1%), answer-type agreement, and a failure-category analysis on the 1,133 non-empty test questions.

## Results (test set)

| Model | Exact match | Answer-type agreement |
|---|---|---|
| `t5-small`, zero-shot | 0.0% | 15.7% |
| `t5-small`, fine-tuned | 1.9% | 92.1% |

The model learns the format of answers but rarely the correct value: most questions need arithmetic over table cells, which this small model cannot do (77% of predictions are numbers that appear nowhere in the input). It is a coursework demonstration and must not be used for real financial decisions. See the notebook for the full analysis and responsible-AI discussion.
