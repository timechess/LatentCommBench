<div align="center">

# LatentCommBench

**Benchmarking and Diagnosing Latent Communication in Multi-Agent LLM Systems**

Yicheng Tao · Yitian Wang · Haotian Liu · Hongteng Xu

[![arXiv](https://img.shields.io/badge/arXiv-2612.03355-b31b1b?logo=arxiv)](https://arxiv.org/abs/2612.03355v1)
[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](pyproject.toml)

[Project Page](https://timechess.github.io/LatentCommBench/)

[Setup](#environment-and-setup) · [Main Experiments](#main-experiments) · [Ablations](#mechanism-ablations) · [Layout](#metrics-and-repository-layout) · [Citation](#citation)

</div>

---

How much do LLM agents gain by exchanging latent states instead of natural-language text? **LatentCommBench** benchmarks seven latent communication methods against single-model and text-based multi-agent baselines across nine datasets under two distinct protocols:

| Protocol | Setup | Benchmarks |
|---|---|---|
| **Shared-Input Collaboration** | All agents see the input question | GSM8K, MATH-500, HumanEval+, MBPP+, ARC-Challenge, MMLU-Redux |
| **Private-Evidence Transfer** | Two senders see separate documents; only the receiver sees the question | HotpotQA, MuSiQue, QASPER |

A full-context **Single** model serves as the reference baseline in both settings.

## Environment and Setup

Run all commands from the repository root.

> **Hardware & Security Notes**
> - **Reference environment:** Experiments in the paper were run on 2× NVIDIA A100 80 GB GPUs using BF16 and a target batch size of 32 per worker.
> - **Code execution:** Scoring HumanEval+ and MBPP+ executes model-generated code. Run evaluations in an isolated environment without sensitive files or credentials.

### 1. Install dependencies

```bash
uv sync --locked
```

### 2. Download model checkpoints

Download the default `Qwen3-4B` and `Qwen3-1.7B` snapshots:

```bash
uv run python -m scripts.download_models
```

- **For learned methods:** Add `--training` to also fetch the `Qwen3-0.6B` tokenizer (used by C2C) and `OpenHermes-2.5` (used by all learned methods):
  ```bash
  uv run python -m scripts.download_models --training
  ```
- **For Appendix D (cross-family pairs):** Add `--llama` to download `Meta-Llama-3.2-1B-Instruct` (requires gated model access from the provider).

### 3. Download and prepare datasets

Download the evaluation benchmarks, prepare standardized splits, and fetch the ARC training sources (ARC-Easy and ARC-Challenge train/validation Parquet files):

```bash
uv run python -m scripts.download_data
uv run python -m latentcommbench.data.prepare
uv run python -m scripts.download_training
```

Dataset preparation stores scoring references separately from model inputs.

## Main Experiments

### Training-Free Methods and Controls

Reproduces the training-free rows of **Tables 2 and 3** across three evaluation seeds (`42`, `0`, `1`):

- **Shared-input runs:** Single (1.7B and 4B), four-agent TextMAS, LatentMAS, and KITE at 1.7B, plus two-agent TextMAS (4B sender → 1.7B receiver).
- **Private-evidence runs:** All models at 4B, adding KVComm and CacheBack.

```bash
uv run python -m recipe.eval_all_queue \
  --output outputs/eval/main-free \
  --gpus 0 1 \
  --seeds 42 0 1
```

**Notes & options:**
- KITE is automatically calibrated on 300 MedQA and 50 GSM8K training inputs per model.
- KVComm selects one unlabeled input per benchmark (seed `42`) and retains it during evaluation.
- Use `--settings shared` or `--settings private` to run a single protocol, and `--methods` to filter specific methods.

### Learned Methods

Prepares ARC supervision, trains **DenseComm**, **Draft-KV**, and **C2C** from their configured initializations, and evaluates the selected checkpoints across all three seeds (completing **Table 2**):

```bash
uv run python -m recipe.train_shared \
  --gpus 0,1 \
  --output outputs/training/main \
  --eval-output outputs/eval/main-trained \
  --seeds 42 0 1
```

**Notes & checkpoint selection:**
- Each interface is trained once and evaluated across all three seeds. The launcher builds filtered receiver trajectories for DenseComm and C2C, and unguided sender drafts for Draft-KV.
- Both `--output` and `--eval-output` must be new directories. Use `--methods C2C` to train a subset or `--dry-run` to preview the execution plan.
- Selected weights are recorded in `outputs/training/main/<method>/evaluation.yaml`:
  - **DenseComm:** `final.pt`
  - **C2C:** best projector checkpoint
  - **Draft-KV:** `best.ckpt` when eligible, otherwise `last.ckpt`
- To re-run evaluation without retraining, pass the generated `evaluation.yaml` to `recipe.eval_all_queue --configs` with a fresh `--output` and `--seeds 42 0 1`.

### Aggregating Results

Per-seed task scores are written to `summary.json` under each evaluation root (check `blocked.json` if any weights are missing):

1. Report the **mean and standard deviation** across seeds for each task.
2. Within each seed, take the unweighted mean across the six shared-input tasks or the three private-evidence F1 scores.
3. Compute the delta against the corresponding **Single** baseline (`1.7B` for shared, `4B` for private) and average across seeds.

### Appendix D: Cross-Family Model Pairs

Reproduces **Table 9** (`Qwen3-4B` sender → `Meta-Llama-3.2-1B-Instruct` receiver). Download the gated receiver and launch the background training queue, which builds Llama receiver trajectories while reusing compatible Qwen sender drafts:

```bash
uv run python -m scripts.download_models --training --llama
uv run python -m recipe.train_heterogeneous_pair --gpus 0,1
```

Wait until `"status"` reaches `"complete"` in `outputs/queues/qwen3-4b--llama3.2-1b/status.json`, then evaluate the additional suites (using the `4B` Single reference from Table 2):

```bash
uv run python -m recipe.eval_all_queue --output outputs/eval/appendix-d --gpus 0 1 \
  --configs recipe/baselines/{config-llama3.2-1b,text-llama3.2-1b,text-4b,text-draft-qwen3-4b-llama3.2-1b}.yaml \
  recipe/{LatentMAS,KITE}/config-{4b,llama3.2-1b}.yaml \
  recipe/{C2C,DenseComm,DraftKV}/config-qwen3-4b-llama3.2-1b.yaml
```

*(Requires Bash brace expansion.)*

## Mechanism Ablations

Each diagnostic module writes machine-readable JSON/JSONL artifacts to a fresh output directory without modifying main recipe configurations. Commands default to the paper's seed-42 cohorts; pass `--help` to any module to customize GPU assignment or cohort size.

### Message Content and Injection Strength

Reproduces **Figures 2–3** and **Tables 10–15** on 256 ARC-C, 128 MATH-500, and 128 MMLU-Redux questions. Replays the receiver under matched, resampled, zeroed, Gaussian, and swapped messages.

> **Prerequisite:** Complete both main experiment workflows first so calibration files and learned checkpoints are available.

```bash
set -e
for method in LatentMAS KITE C2C DenseComm DraftKV; do
  out="outputs/ablations/causal/$method"
  args=()
  case "$method" in
    C2C|DenseComm|DraftKV) args=(--suite "outputs/training/main/$method/evaluation.yaml") ;;
  esac
  uv run python -m recipe.diagnostics.causal.run --method "$method" --output "$out" "${args[@]}"
  if [[ "$method" != DraftKV ]]; then
    uv run python -m recipe.diagnostics.causal.follow --audit "$out"
  fi
  if (( ${#args[@]} )); then
    uv run python -m recipe.diagnostics.causal.injection "$out"
  fi
  uv run python -m recipe.diagnostics.causal.summary "$out"
done
```

Draft-KV uses its own drafts as donor answers. Each `summary.json` reports accuracy, paired flips, KL divergence, and donor metrics; learned methods additionally record layerwise injection statistics.

### Attention, Masking, and Batch Sensitivity

- **`dev512`:** Measures final-agent attention by layer (**Figure 4**, **Table 16**) and evaluates LatentMAS with previous prompt keys, latent keys, or both masked on the 512-question ARC-C / MATH-500 / MMLU-Redux cohort (**Table 4**).
- **`batch_sensitivity` & `text_hidden_batch`:** Compares batch sizes 1 vs. 8 on 128 ARC-C questions (**Figure 5**), using the saved TextMAS response as the fixed-text control.
- **`cacheback_no_latent`:** Evaluates zero latent steps against the seed-42 CacheBack main run at compression factor 2 (**Table 5**).

```bash
uv run python -m recipe.diagnostics.continuous_states.dev512 --output outputs/ablations/continuous
uv run python -m recipe.diagnostics.continuous_states.batch_sensitivity --output outputs/ablations/batch-sensitivity --gpus 0 1
uv run python -m recipe.diagnostics.continuous_states.text_hidden_batch \
  --source outputs/ablations/batch-sensitivity/TextMAS --output outputs/ablations/fixed-text
uv run python -m recipe.diagnostics.continuous_states.cacheback_no_latent --output outputs/ablations/cacheback-no-latent
```

### Evidence Budgets

- **F1 & retention sweeps (Figure 6):** Evaluated across all 7,405 HotpotQA development questions.
- **KVComm attention (Table 17):** Evaluated on the fixed 32-question subset.
- **CacheBack layer selection:** Compares all-layer scoring against layers 17–23 at zero latent steps.

```bash
uv run python -m recipe.diagnostics.private.sweep --method KVComm --output outputs/ablations/kvcomm-layers --ratios .3 .4 .5 .6 .7 .8 .9 1
uv run python -m recipe.diagnostics.private.sweep --method CacheBack --output outputs/ablations/cacheback-compression --compressions 2 4 8
uv run python -m recipe.diagnostics.private.attention --output outputs/ablations/kvcomm-attention --samples 32
uv run python -m recipe.diagnostics.private.cacheback_full_retention --output outputs/ablations/cacheback-retention
uv run python -m recipe.diagnostics.private.cacheback_layer_selection --output outputs/ablations/cacheback-selection
```

## Metrics and Repository Layout

### Reported Metrics

- **Task Score:** Computed from final generated answers or sandboxed code execution.
- **Latency:** Synchronized GPU time per example.
- **Payload:** Logical per-hop tensor and UTF-8 message bytes (including masks, padding, and CacheBack feedback); reflects logical volume rather than physical network transfer.
- **Execution Logs:** Raw run outputs also record effective batch sizes and OOM retries.

### Directory Structure

- `src/latentcommbench/` — Core framework, dataset preparation, and evaluation infrastructure.
- `recipe/<method>/` — Method implementations, model-pair configs, and training/evaluation entrypoints.
- `recipe/diagnostics/` — Paper ablation scripts and raw metric aggregation.
- `scripts/` — Model and dataset download helpers.
- `data/`, `models/`, `outputs/` — Local inputs and experiment artifacts (git-ignored).

### Licenses

Provider licenses govern all downloaded models and datasets. Adapted code from [Draft-KV](recipe/DraftKV/official/LICENSE) and [CacheBack](recipe/CacheBack/LICENSE.upstream) retains its original upstream license notices.

## Citation

```bibtex
@misc{tao2026latentcommbench,
  title = {{LatentCommBench}: Benchmarking and Diagnosing Latent Communication in Multi-Agent {LLM} Systems},
  author = {Yicheng Tao and Yitian Wang and Haotian Liu and Hongteng Xu},
  year = {2026},
  eprint = {2612.03355},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}
```
