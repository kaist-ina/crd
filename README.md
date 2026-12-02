# CRD \[NeurIPS 2026\]

> Collaborative Reasoning Distillation via Cross-Feedback and Coherent Curation

[Paper](https://arxiv.org/abs/2610.09587)

CRD is a multi-teacher reasoning distillation framework that replaces outcome-only chain filtering with step-level collaborative curation. Diverse teachers (`DeepSeek-R1` and `Gemini 2.5 Flash Thinking`) iteratively critique and refine each other via **Cross-Feedback**, dual step-wise judges (`JudgeLM-7B` and `xVerify-0.5B`) score intermediate steps independently of final answers, **Thinking Path** stitches coherent high-scoring steps across teachers with Viterbi dynamic programming, and **RQO (Reasoning Quality Optimization)** with an **Optimal Budget** curriculum (`32K → 10K → 1K`) transfers these trajectories to student models across `1.5B` to `30B-A3B` scales using 50K curated examples.

![](img/crd_pipeline_overview.png)

## Main Results

Pass@1 accuracy (%) across math, code, and STEM benchmarks using **50K** curated examples (12× less than DeepSeek-R1-Distill's 600K reasoning corpus and 2.7× less than ProRL's 136K):

| Model | MATH-500 | AIME'24 | AIME'25 | LiveCodeBench | GPQA-Diamond |
|---|---:|---:|---:|---:|---:|
| DeepSeek-R1-Distill-Qwen-1.5B | 83.9 | 28.9 | 22.0 | 16.9 | 32.9 |
| **CRD-1.5B** | **91.1** | **46.9** | **35.1** | **27.2** | **39.7** |
| Qwen3-1.7B | 93.4 | 48.3 | 36.8 | 33.2 | 40.1 |
| **CRD-1.7B** | **94.5** | **50.3** | **42.2** | **37.3** | **42.9** |
| Qwen3-4B | 97.0 | 73.8 | 65.6 | 54.2 | 55.9 |
| **CRD-4B** | **97.3** | **76.2** | **70.3** | **57.4** | **58.7** |
| Qwen3-30B-A3B | 98.0 | 80.4 | 70.9 | 62.6 | 65.8 |
| **CRD-30B-A3B** | **98.3** | **82.5** | **73.2** | **65.9** | **67.2** |

## Project Structure

```text
crd/
├── configs/
│   ├── default.yaml                  # Paper default hyperparameters
│   └── smoke.yaml                    # Offline mock smoke test (no API key, no GPU)
├── recipes/
│   ├── example_data_config.yaml      # Example JSONL input schema & decontamination config
│   ├── crd_1.5b_rqo.yaml             # Reference training recipe (1.5B, RQO + Optimal Budget)
│   ├── crd_1.5b_sft.yaml             # Reference baseline recipe (1.5B, same-data SFT)
│   └── accelerate_configs/
│       └── zero2.yaml                # Base Accelerate / DeepSpeed ZeRO-2 template
├── crd/
│   ├── prompts.py                    # Cross-feedback review (App. A) & T-LCM judge prompts (App. B)
│   ├── backends/                     # DeepSeek/vLLM (OpenAI-compat), Gemini, embedders, mocks
│   ├── data/decontam.py              # 13-gram benchmark decontamination utility (Sec. 3)
│   ├── verify/                       # Math equivalence, sandboxed code execution, logic verification
│   ├── scoring.py                    # 25% trimmed mean & divergence penalty (Sec. 2.2)
│   ├── thinking_path.py              # Step alignment + Viterbi DP stitching (Sec. 2.3, App. C)
│   ├── rqo.py                        # Quality margin, EMA Z-normalizer, budget penalty (Sec. 2.4)
│   ├── train/rqo_trainer.py          # RQO / SFT trainer with optional PEFT LoRA & budget curriculum
│   └── stages/                       # Modular JSONL stages (data, cross_feedback, verify, judge, thinking_path, pairs, train)
└── tests/                            # Unit tests & offline pipeline smoke test
```

## Setup

The codebase targets the **2025 H1 Open-R1 / TRL** stack (`Python 3.11`, `PyTorch 2.6`, `Transformers 4.51+`, `TRL 0.16+`, `PEFT`, `Accelerate`, `DeepSpeed`, and `vLLM 0.8.5+`).

```bash
git clone https://github.com/kaist-ina/crd
cd crd

uv venv --python 3.11 .venv
source .venv/bin/activate

# 1) Core + training stack (CUDA 12.4/12.6 on H100)
uv pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
uv pip install -e ".[all]"

# 2) Optional: FlashAttention-2 (recommended for 32K context) & vLLM (for local judges)
uv pip install flash-attn==2.7.4.post1 --no-build-isolation
uv pip install "vllm>=0.8.5,<0.9.2"
```

> For Blackwell GPUs (e.g., RTX 5090 / CUDA 12.8), install `torch>=2.7.0` from `https://download.pytorch.org/whl/cu128` before `uv pip install -e ".[all]"`.

## Usage

### Quick Smoke Test (No API Key, No GPU)

Run the full unit test suite and offline curation smoke pipeline with mock teachers and judges:

```bash
python -m unittest discover -s tests -t .
python -m crd.cli run --config configs/smoke.yaml
```

### 1. Curation Pipeline (Given a Prepared JSONL Problem File)

Prepare your problem file in the standard JSONL format (see `recipes/example_data_config.yaml` and `tests/fixtures/toy_problems.jsonl`), set teacher API keys, and serve the two step-wise judges locally:

```bash
export DEEPSEEK_API_KEY="YOUR_DEEPSEEK_KEY"
export GEMINI_API_KEY="YOUR_GEMINI_KEY"

# Serve step-wise judges (one GPU each)
vllm serve BAAI/JudgeLM-7B-v1.0 --port 8001 &
vllm serve IAAR-Shanghai/xVerify-0.5B-I --port 8002 &

# Run curation stages (resumable JSONL checkpoints per stage)
python -m crd.cli run --config recipes/example_data_config.yaml \
    --set data.problems_file=path/to/problems.jsonl \
    --stages data,cross_feedback,verify,judge,thinking_path,pairs
```

This writes `stitched.jsonl` / `sft.jsonl` (Thinking Path trajectories) and `pairs_B{32768,10240,1024}.jsonl` (budget-staged RQO preference pairs) under `run_dir`.

### 2. Student Training (RQO & Same-Data SFT)

Adjust `recipes/accelerate_configs/zero2.yaml` (or your own Accelerate/DeepSpeed config) and batch/LoRA settings to match your hardware and student backbone:

```bash
# Reference RQO training (1.5B)
accelerate launch --config_file recipes/accelerate_configs/zero2.yaml \
    -m crd.cli train --config recipes/crd_1.5b_rqo.yaml --set run_dir=runs/my_curation

# Same-data SFT baseline
accelerate launch --config_file recipes/accelerate_configs/zero2.yaml \
    -m crd.cli train --config recipes/crd_1.5b_sft.yaml --set run_dir=runs/my_curation
```

Any config field can be overridden via `--set key.subkey=value` (e.g., `--set thinking_path.lambda=0.5`, `--set train.student=Qwen/Qwen3-4B`, or `--set train.lora.enabled=true`).

## Scope & License

- **Code & reference recipes only**: Generated teacher trajectories and trained student checkpoints are not distributed in this repository to respect third-party teacher API terms of service.
- **License**: Released for **noncommercial research, evaluation, and educational purposes only** under the [KAIST INA Lab License](LICENSE). Direct commercial deployment, productization, or sale requires a separate commercial license from INA LAB.

## Citation

```bibtex
@inproceedings{kim2026crd,
  title={Collaborative Reasoning Distillation via Cross-Feedback and Coherent Curation},
  author={Taehoon Kim and Seunggeun Cho and Dongsu Han},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2026},
  eprint={2610.09587},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
}
```
