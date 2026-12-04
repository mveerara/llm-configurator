# LLM Configurator — code and results (v1)

Companion files for the paper **"A Tunable Heir: Noise-Gated Layer-wise Merging of Language-Specialised LLM Parents"**, version 1.
Paper: https://doi.org/10.5281/zenodo.24781408  
Code and results (this package, archived): https://doi.org/10.5281/zenodo.24783615  
Author ORCID: https://orcid.org/0009-0007-2335-7992 · Portfolio: https://mukun1234.netlify.app

Everything here was run on Qwen2.5-0.5B (`Qwen/Qwen2.5-0.5B`), first on free Colab GPUs and later on a laptop CPU (14 threads, 16 GB memory, no GPU).
Every result file records its own settings and noise seeds.

## What is inside

| Folder | Contents |
|---|---|
| `code/instrument/` | The noise instrument: noise floor (exp0), pseudo-noise layer probe (exp1), masked frame and core (exp1b), confirmation (exp1c) |
| `code/parents_and_birth/` | Building the English and Tamil parents, saving their layers, layer-wise breeding, random birth, spectral check, reports |
| `code/evaluation/` | Goal check (inheritance, bridge, modern Tamil), base-model control, byte-level child and inside lens |
| `code/upbringing/` | Upbringing under the band gate with fresh noise: v1 (2% band), v3 (band sweep 2/5/10%), replication with fresh seeds |
| `code/shakespeare_test/` | Parents for any family and seed (`build_parent_any.py`), the Shakespeare test (`shakespeare_child.py`), its verdict (`shakespeare_report.py`), and `tune_run.py` for any setting requested from the results explorer |
| `code/colab_notebooks/` | The Colab and Kaggle notebooks used for the GPU runs |
| `code/windows_runs/` | The Windows batch files used for the laptop runs (set up, restore parents, band sweep, replication, Shakespeare test) |
| `results/` | Reports, logs and JSON results for every experiment, in paper order (see below) |
| `figures/` | Figures 1–5 of the paper |

## Paper section → files

| Paper section | Results folder | Main script |
|---|---|---|
| 2.2 The noise instrument | `results/00_instrument/` | `code/instrument/` |
| 3.3 The child inherits, 3.4 At birth | `results/01_parents_and_birth/` | `build_parents.py`, `breed.py`, `goal_check.py`, `control_check.py` |
| 3.5 Random birth | `results/02_random_birth/` | `random_birth.py`, `random_birth_report.py` |
| 3.6 Upbringing at 2% | `results/03_upbringing_v1_2pct/` | `upbringing.py` |
| 3.7 Byte-level reading, 3.8 Inside lens, 3.9 Open prompts | `results/04_byte_child/` | `byte_child.py` |
| 3.1 Main result: the band sweep | `results/05_band_sweep/` | `upbringing_v3_any.py` |
| 3.1 Replication with fresh seeds | `results/06_replication/` | `upbringing_rep.py` |
| 3.10 The Shakespeare test | `results/07_shakespeare_test/` | `build_parent_any.py`, `shakespeare_child.py`, `shakespeare_report.py` |

## Data (public, loaded at run time)

- English: `Salesforce/wikitext` (wikitext-103 and wikitext-2); Tamil: `wikimedia/wikipedia` (20231101.ta)
- Tamil scripture: `arunx/ProjectMadurai` (Thiruvasagam), `kodebot/Thirukural_tamil_with_meaning`
- Kural → English meaning pairs (upbringing lessons and the 120 held-out bridge items): `udit-k/Thirukural-EnglishMeaning`
- Shakespeare: `karpathy/tiny_shakespeare` (falls back to the original `input.txt`, split 90 / 5 / 5)
- General English check: `openai/gsm8k`

Dataset terms are those of each source. No dataset text is redistributed here beyond short model outputs quoted in reports.

## Not included

- **Model weights.** Each parent's decoder layers are 1.4 GB. They are rebuilt exactly with the scripts above and the recorded seeds (1234 for the first families, 4321 for the second Shakespeare family).
- **`eval_data.pt`.** The cached held-out chunks; rebuilt by `build_parents.py` from the public datasets.
- **The keys to the two blind marking sheets** (`open_prompts_blind.md`, `shakespeare_blind_sheet.md`), kept back so the sheets can still be marked blind.

## Rerunning

Python 3.10+, PyTorch, `transformers`, `datasets`, `safetensors`, `numpy`. On Windows the batch files in `code/windows_runs/` show the exact command lines; set `PYTHONUTF8=1` for Tamil text. A GPU is used when present; on CPU the scripts switch to smaller micro-batches (same effective batch) and, for upbringing, Adafactor to fit in memory, as recorded in each results file.

Noise seeds of the Shakespeare test: family A 4115805604 and 3435681042; family B 1044209186 and 2814606313; Wikipedia control 1452782211. Seeds of all other runs are in their results JSON.

## Licence

Code: MIT (see `LICENSE`). Results, figures and reports: CC BY 4.0, as for the paper.
