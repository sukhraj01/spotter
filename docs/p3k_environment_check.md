# Environment check (Phase 3K)

The shipped predictions were produced on Python 3.14.0 with `requirements.txt`. `requirements-compat.txt` (version ranges) was tested on older Pythons with the full path of someone cloning the repository: fresh virtual environment, `pip install -r requirements-compat.txt`, `scripts/setup_data.sh`, `scripts/predict.sh`, `scripts/verify_outputs.sh`. All runs were on one machine (macOS, arm64); Linux, Windows, other processors and other BLAS builds were not tested. Differences are against the recorded outputs (`docs/reference_outputs/candidate_v3/`, sha256 equal to `docs/recorded_hashes.sha256`), in dollars per row.

| environment | Python | numpy | pandas | scipy | scikit-learn | lightgbm | statsmodels | matplotlib | predict.sh (s) | validation rows: max / mean abs diff | rows over $0.01 / over $1 | December rows: max abs diff | CSV bytes identical | PNG sha256 equals recorded |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tested stack: Python 3.14.0, requirements.txt (fresh clone, cold) | 3.14.0 | 2.5.5 | 2.3.3 | 1.18.1 | 1.9.1 | 4.7.0 | 0.15.0 | 3.11.2 | 63 | 0.00 / 0.0000 | 0 / 0 | 0.00 | True | True |
| Python 3.11, newest allowed versions | 3.11.14 | 2.4.6 | 2.3.3 | 1.17.1 | 1.9.1 | 4.7.0 | 0.15.0 | 3.11.2 | 55 | 0.00 / 0.0000 | 0 / 0 | 0.00 | True | True |
| Python 3.11, oldest allowed versions | 3.11.14 | 1.26.0 | 2.0.0 | 1.11.0 | 1.3.0 | 4.4.0 | 0.14.0 | 3.8.0 | 78 | 0.00 / 0.0000 | 0 / 0 | 0.00 | True | False |
| Python 3.10, newest allowed versions | 3.10.22 | 2.2.6 | 2.3.3 | 1.15.3 | 1.7.2 | 4.7.0 | 0.15.0 | 3.10.9 | 72 | 0.00 / 0.0000 | 0 / 0 | 0.00 | True | False |
| Python 3.9, newest allowed versions | 3.9.25 | 2.0.2 | 2.3.3 | 1.13.1 | 1.6.1 | 4.6.0 | 0.14.6 | 3.9.4 | 75 | 0.00 / 0.0000 | 0 / 0 | 0.00 | True | False |
| Python 3.9, oldest allowed versions | 3.9.25 | 1.26.0 | 2.0.0 | 1.11.0 | 1.3.0 | 4.4.0 | 0.14.0 | 3.8.0 | 98 | 0.00 / 0.0000 | 0 / 0 | 0.00 | True | False |

Result: in all 5 older-Python environments the install worked, `predict.sh` ran in 55 to 98 s, and the validation predictions and the 31 December rows differed from the recorded files by at most $0.00: the CSV files were byte-identical. The December chart PNG is not byte-identical when the matplotlib build differs (the chart inputs are), which is why its sha256 is informational in `verify_outputs.sh`.

## Minimum Python version

- Oldest version tested: Python 3.9 (with the newest allowed package versions and, where listed, the oldest).
- Dependency floors: numpy 1.26 and matplotlib 3.8 need at least Python 3.9, so 3.9 is the minimum of `requirements-compat.txt`; Python 3.8 was not tested and cannot satisfy those lower bounds.
- The code itself uses no syntax newer than Python 3.7 (`vermin` over `src/`, `scripts/`, `score.py`, `tests/`); no change to `src/` was needed or made.
- lightgbm: macOS arm64 wheels start at 4.4.0 (4.0.0 to 4.3.0 are built from source and failed to build here), hence `lightgbm>=4.4`.
- `requirements-compat.txt` and the assessment's own `requirements.txt` install together in one environment (`pip check` clean) on Python 3.9, 3.10 and 3.11.

## verify_outputs.sh tolerance

On the tested stack the two CSV files must equal the recorded sha256 values. On another stack a sha256 difference is not a failure by itself: the script reports the maximum and mean absolute difference against `docs/reference_outputs/candidate_v3/` and passes, with the notice 'environment differs from the tested stack', when the maximum is at most $1.00 and the mean at most $0.05 per row. Justification: the measured maximum difference over the 5 older environments is $0.00; the tolerance is two orders of magnitude below the model's error (MAE about $97 per load) so it cannot hide a model change, and far above floating-point rounding (the files hold cents). It is a judgement, not a measurement of platform noise: no other operating system or numerical-library build was available.
