# Freight rate prediction: candidate-v3

Predicts `posted_rate` for 12,000 validation loads (November-December 2025) from 48,000 labelled loads (January-October 2025), including loads in cities that never appear in training. The model is a log-linear hierarchical model with shrunk city and lane effects and a region fallback for unseen cities, Huber-style outlier down-weights, a small LightGBM correction fitted on out-of-fold residuals, a post-hoc quarter-end term for December Flatbed/Reefer loads, and a December level equal to the training level plus day-of-week. It was validated with time-forward rolling origins, a city holdout and a paired week-block bootstrap. On the development folds (rolling origins R4-R6, seen-city and new-city rows weighted 88/12 like the validation file) its MAE is 97.06 dollars against 117.65 for a ridge baseline (difference -20.59 [-22.06, -19.01], 95% paired week-block bootstrap). These are development scores, not a held-out test: the validation labels do not exist.

The report with the validation approach, the fixed December chart and one proof panel per finding is [`report/report.pdf`](report/report.pdf). The complete model recipe is [`docs/model_spec.md`](docs/model_spec.md).

## Quick start

```bash
git clone <this repository> && cd <this repository>
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt            # the exact tested stack (Python 3.14.0); on any other Python (3.9 or newer) use the next line INSTEAD
# .venv/bin/pip install -r requirements-compat.txt   # version ranges, tested on Python 3.9, 3.10 and 3.11 (see "Environment" below)
sh scripts/setup_data.sh /path/to/folder/with/the/original/files   # copies the four assessment CSVs into data/ under the names the code uses and checks their sha256
sh scripts/predict.sh                                              # about one minute cold, about 30 s warm
sh scripts/verify_outputs.sh                                       # schema, IDs equal to the template, no NaN, official score.py, outputs against docs/recorded_hashes.sha256
```

### The assessment README's file names and scorer command

The assessment README expects `data/train_test.csv`, `data/validation.csv`, `data/validation_predictions_template.csv` and `data/december_chart_inputs.csv`; the original files are hyphenated (`train-test.csv`, `validation-predictions-template.csv`, `december-chart-inputs.csv`), and `setup_data.sh` copies them to the underscored names (and checks them). The completed files are written to `outputs/candidate_v3/`, so the scorer command of the assessment README reads, from the repository root after `predict.sh`:

```bash
python -m pip install -r requirements.txt        # this repository's pinned requirements include everything score.py imports (matplotlib, numpy, pandas); on an older Python: requirements-compat.txt instead
python score.py --predictions outputs/candidate_v3/validation_predictions.csv --december-predictions outputs/candidate_v3/december_chart_inputs.csv
```

(`predict.sh` already runs exactly this and writes the chart to `outputs/candidate_v3/scorer_results/candidate_december.png`.) The submitted `validation_predictions.csv` is `outputs/candidate_v3/validation_predictions.csv`, header `load_id,predicted_rate`, 12,000 unique ids.

`predict.sh` writes, in `outputs/candidate_v3/`: `validation_predictions.csv` (`load_id,predicted_rate`, 12,000 rows in template order), `december_chart_inputs.csv` (31 rows) and `scorer_results/candidate_december.png` (the December chart produced by the provided `score.py`). `verify_outputs.sh` prints PASS lines and exits non-zero on any mismatch. The raw assessment data is not included in this repository.

Expected sha256 of the outputs (`docs/recorded_hashes.sha256`):

| file | sha256 |
|---|---|
| `outputs/candidate_v3/validation_predictions.csv` | `21d73cd99656aa9b8741a701f8e204896f01719862a831cec787961fd59d0873` |
| `outputs/candidate_v3/december_chart_inputs.csv` | `2e30956456fcb58b53f29645bc96e739d5ed8b6b69c126ffaf0b222e265da307` |
| `outputs/candidate_v3/scorer_results/candidate_december.png` | `82ea3f6f07524f735dbd1b1c0edf86efe1147780967ce27f66ba5a127b97c50e` (tested stack only: depends on the matplotlib and font build) |

The earlier model, candidate-final, is kept and reproducible (`sh scripts/predict_candidate_final.sh`, then `sh scripts/verify_outputs.sh outputs/candidate`); recorded sha256 of `outputs/candidate/validation_predictions.csv`: `b4ff89b03b70cfb38984af0c723733b0c749c77f3e727056974320121bac1458`, of `outputs/candidate/december_chart_inputs.csv`: `d04ce1d985ebbd28669448c0385c39e673064aca162e23b27f05ec99a2af6be4`.

## Full pipeline from the raw data

```bash
sh scripts/run_all.sh        # about 3.4 hours (12,171 s measured in a fresh clone), regenerates every table, figure and log from the raw data
.venv/bin/python -m pytest -q tests
```

The test suite takes a few minutes. On a fresh clone two tests are reported as skipped, each with its reason: one compares against cached harness results under `reports/cache/`, which `run_all.sh` creates; one needs the Phase 1 tracer outputs, which are not part of this repository.

## Project structure

| path | content |
|---|---|
| `src/` | library: cleaning, features, regions, models, evaluation harness, bootstrap; `final_model.py` = candidate-final, `p3b_*` / `p3c_*` = the later components, `p3c_final_v3.py` = the shipped model |
| `scripts/` | experiments, shell entry points (`predict.sh`, `verify_outputs.sh`, `run_all.sh`, `setup_data.sh`), report generator (`build_report.py`) and its checker (`check_report.py`) |
| `tests/` | leakage canaries, order-independence, spec checks, reproducibility |
| `reports/` | findings per phase, `tables/` (every number in the report), `figures/`, `logs/` |
| `docs/` | `reference_outputs/` (the recorded predictions `verify_outputs.sh` compares with), `p3k_environment_check.md`, `model_spec.md` (recipe), `model_spec_parameters.md` (every free parameter, machine-checked), `experiment_log.md`, `assumptions.md`, the two pre-registration documents, `p3e_findings.md`, `p3e_corrections_log.md` |
| `outputs/` | `candidate_v3/` is the shipped model; `candidate/` (candidate-final) and `candidate_v2/` (weighted stack without the GBM layer) are kept and reproducible |
| `report/` | `report.pdf` |

## Environment

**Tested stack (byte-identical outputs).** Python 3.14.0 on macOS 15.7.1 (arm64) with the versions in `requirements.txt`: seed 42, single-threaded numerical libraries, rows in a canonical order (`load_id`). The outputs were byte-identical across repeated runs and in a fresh clone with a fresh virtual environment, and they equal the sha256 values above.

**Other Python versions: `requirements-compat.txt`** (version ranges consistent with the assessment's own `requirements.txt`; both files install together in one environment, `pip check` clean). Tested with `setup_data.sh`, `predict.sh` and `verify_outputs.sh` on the same machine (macOS 15.7.1, arm64) in 5 fresh virtual environments: Python 3.9, 3.10 and 3.11, newest and oldest allowed package versions (`docs/p3k_environment_check.md`, `reports/tables/p3k_environment_check.csv`). Install worked in each, `predict.sh` took 55 to 98 seconds, and the validation predictions and the 31 December rows were identical to the recorded files (maximum difference $0.00; rows differing by more than $0.01: 0; by more than $1: 0): the CSV files were byte-identical in those environments. **Python 3.9 is the oldest version tested and the minimum supported** (the numpy and matplotlib lower bounds need at least 3.9; the code uses no syntax newer than Python 3.7). Other operating systems, processors and numerical-library builds were not tested, so identical bytes are not claimed there: floating-point differences in the libraries could change low-order digits.

**What `verify_outputs.sh` does about that.** Schema, IDs, finite and positive values and the official `score.py` are always hard checks. On the tested stack the sha256 of the two CSV files must equal the recorded values. On another stack, a sha256 difference is reported with the maximum and mean absolute difference against the recorded outputs (`docs/reference_outputs/`) and passes, with a notice that the environment differs from the tested stack, when the maximum is at most $1.00 and the mean at most $0.05 per row (the measured difference above was $0.00; the tolerance is far below the model's error of about $97 per load and far above floating-point rounding). The December chart PNG depends on the matplotlib and font build, so its sha256 is informational: the script checks that the chart inputs match and that `score.py` created a valid PNG. The recorded PNG hash below holds on the tested stack only.

## How the model was checked

Candidate-final and the weighted stack were rebuilt blind from the written specification in a separate folder, checked with leakage canaries and deliberately injected bugs, and reproduced exactly; the boosted layer was reproduced within tolerance, not exactly. The bootstrap/Holm adjudication, the new-city holdout, the early-origin check and the scale sweep were not re-run in the blind rebuild. Details: `docs/p3e_findings.md` section 3. In file names and older text, "audit" (for example `freight-rate-audit`, `p3e_audit3_*`) refers to this rebuild-and-check procedure.
