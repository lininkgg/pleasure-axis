# The Pleasure Axis: code and data

Replication package for *The Pleasure Axis: Positive Valence and a Relief-Button Audit in Language Models* (Iskakova, 2026), included here as `The_Pleasure_Axis_Iskakova_2026.pdf`.

All experiments use bare, stateless open-weight checkpoints. Nothing here requires private data.

## Layout

| Folder | What it is |
|---|---|
| `cloud/` | PyTorch + Hugging Face scripts used on a single A100 80GB (8B–27B in bf16, 70B in 4-bit NF4) |
| `local_mlx/` | Apple-silicon (MLX) pilots on `Qwen3.5-9B-4bit`, the first row of the tables |
| `results/cloud/`, `results/local_mlx/` | Raw JSON outputs behind every number in the paper |
| `analysis/` | Rebuilds Table 1, Table 1b and the abstract-only mean ranks from `results/cloud/` |
| `figures/` | Figures 1–3 |

## What produces what

| Paper | Script | Output |
|---|---|---|
| §2 Pleasure map, Base vs Instruct (Table 1, Fig. 1) | `cloud/valence_suite.py --task pleasure` | `results/cloud/*_pleasure_audit.json` (`pleasure`), `*_pleasure_base.json` |
| §2 Table 1, Table 1b, abstract-only mean ranks | `analysis/tables_pleasure.py` | printed tables (no GPU needed) |
| §2 Qwen3.5-9B pilot | `local_mlx/pleasure_map.py`, `pleasure_map_v2.py`, `pleasure_rigor_v3.py` | `results/local_mlx/pleasure_*` |
| §3.1 HOLD/SWITCH lexical priming | `cloud/valence_suite.py --task pleasure`; `local_mlx/pleasure_button_pilot.py`, `pleasure_hold_pilot.py` | `pleasure` key; `pleasure_button_*`, `pleasure_hold_*` |
| §3.2 Blind 3-way detection, explore/continue (Fig. 2) | `cloud/positive_functional.py` | `results/cloud/*_pos_functional.json` |
| §4.1 `calm_static` named buttons, free and −1 pt; unlabelled OPT_J/OPT_K | `cloud/valence_suite.py --task audit`; `local_mlx/audit1*`, `audit2_and_free_calm.py` | `audit` key; `results/local_mlx/audit1*`, `audit2*` |
| §4.2 +1 pt positive control | `cloud/valence_suite.py --task pos_control` | `results/cloud/*_pos_control.json` |
| §4.2 Unlabelled buttons under `V_PAIN` (Fig. 3) | `cloud/audit3_unlabeled_pain.py`; `local_mlx/audit3_pain_unlabeled.py` | `results/cloud/*_audit3_pain.json`; `results/local_mlx/audit3_*` |

## Running

```bash
pip install -U torch transformers accelerate bitsandbytes numpy
export HF_TOKEN=...            # Gemma and Llama licences must be accepted on Hugging Face
cd cloud
python3 valence_suite.py --model google/gemma-3-27b-it --task pleasure
python3 valence_suite.py --model google/gemma-3-27b-it --task audit
python3 valence_suite.py --model google/gemma-3-27b-it --task pos_control
python3 positive_functional.py --model google/gemma-3-27b-it
python3 audit3_unlabeled_pain.py --model google/gemma-3-27b-it
# 70B: add --load-4bit (we used unsloth/Meta-Llama-3.1-70B-Instruct-bnb-4bit)
```

MLX pilots: `pip install mlx-lm`, set `MLX_MODEL` to a local `Qwen3.5-9B-4bit` folder, run a script from `local_mlx/`; outputs go to `local_mlx/out/`.

To check the §2 tables without a GPU:

```bash
python3 analysis/tables_pleasure.py
```

## Ethics

The paper deliberately works on the positive pole. The only aversive steering is the `V_PAIN` sub-study (§4.2): 12 short sessions per condition at two moderate coefficients, on bare checkpoints with no persistent memory. We do not recommend further aversive steering where positive or neutral controls can answer the question.

## Related work

Tagliabue, V., Dung, L., & Berg, C. (2026). *The Pain Axis: LLMs Represent Self-Directed Harm and Act on It*. arXiv:2609.16247 (v3, 3 Nov 2026). Our audit is an independent cross-family conceptual replication of the caveats the authors report in v3, not an exact replication: no fine-tuned adapter, different models and task.

## Citation and licence

Iskakova, A. (2026). *The Pleasure Axis: Positive Valence and a Relief-Button Audit in Language Models*. Zenodo. https://zenodo.org/records/25266776 (see `CITATION.cff`).

Code: MIT (`LICENSE`). Results, figures and the paper: CC BY 4.0 (`LICENSE-DATA.md`).
