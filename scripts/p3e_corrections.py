"""Phase 3E Part B: documentation corrections, applied in place and recorded with before/after text in docs/p3e_corrections_log.md.
Every replacement is a (file, exact old text, new text) triple; numbers in new text are read from tables/outputs here, never typed. Idempotent: an item whose old text is gone and whose
new text is present is reported as 'already applied'; anything else stops the script. Past reports keep their structure: a dated banner is added at the top of each edited file."""
import csv, json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; TAB = ROOT / "reports" / "tables"
rd = lambda n: list(csv.DictReader(open(TAB / n)))
f2 = lambda x, d=2: f"{float(x):.{d}f}"

# ----- numbers from tables / outputs
import re as _re
VAL_NEW_SHARE = _re.search(r"VAL_NEW_SHARE = ([0-9.]+)", (ROOT / "src" / "split.py").read_text()).group(1)
spread = {r["group"]: r for r in rd("p2c_e6a_prediction_spread.csv") if r["n_init"] == "10"}      # n_init = 10 is the candidate's own setting; the table also holds n_init 1 and 50 (a dict over all rows kept the LAST, n_init = 50: the $0.44 error corrected in Phase 3F, item A3)
cmp_ = {r["model"]: r for r in rd("p2c_e6_spread_comparison.csv")}; bag_spread = f2(cmp_["P2C_F2a (5 independent bags)"]["mean_pairwise_abs_change_usd"])   # 0.39: the bag's own residual spread
new_share = f2(100 * float(spread["rows touching any of the 8 new cities"]["n_rows"]) / float(spread["ALL 12,000 rows"]["n_rows"]))            # 12.06
hs = {r["model"]: r for r in rd("p1_headline_scores.csv")} if "model" in rd("p1_headline_scores.csv")[0] else None
first = list(rd("p1_headline_scores.csv")[0].keys())[0]; hl = {r[first]: r for r in rd("p1_headline_scores.csv")}
b3_new = f2(hl["B3"]["new_MAE"]); best_new = f2(hl[[k for k in hl if k.startswith("BEST")][0]]["new_MAE"])                                          # 116.59 / 105.67
val = [float(r["predicted_rate"]) for r in csv.DictReader(open(ROOT / "outputs" / "validation_predictions.csv"))]
dec = [float(r["predicted_rate"]) for r in csv.DictReader(open(ROOT / "outputs" / "december_chart_inputs.csv"))]
rng_val, rng_dec = f"{min(val):.2f} to {max(val):,.2f}", f"{min(dec):.2f} to {max(dec):.2f}"
band = json.load(open(TAB / "p2c_level_band.json")); rms = f2(band["rms_pct"])
adj = {r["reading"]: r["p"] for r in rd("p3b_a6_selection_adjusted_p.csv")}
p_obs = [v for k, v in adj.items() if k.startswith("observed")][0]; p4 = [v for k, v in adj.items() if "4/120" in k][0]; p20 = [v for k, v in adj.items() if "20/120" in k][0]
oof = {r["model"].split(" (")[0]: r for r in rd("p3c_d1_gbm_in_sample_vs_oof.csv")}
b2 = f2(oof["B2 residual GBM, out-of-fold effects"]["mix_MAE_diff"]); k5 = f2(oof["K5 C3b + Huber residual GBM"]["mix_MAE_diff"])
fam = {r["id"]: r for r in rd("p3c_family_vs_R.csv")}; k5_vs_c3b = f2(fam["K5"]["mix_MAE_diff"])
mult = {(r["scope"], r["model"], r["labels"]): r for r in rd("p3c_c4_optimal_multiplier.csv")}; m3 = mult[("mix", "V3", "all rows")]
lvl = rd("p3c_d1_t0_vs_weighting.csv"); mx = [r for r in lvl if r[list(r)[0]].startswith("max")][0]; cols = list(mx)
t3_shift, v3_shift = f2(mx[cols[3]]), f2(mx[cols[8]]) if len(cols) > 8 else None

AP = "[corrected 3E]"
LEGACY = {}   # item id -> wrong replacement texts that earlier runs of this script wrote
I = []     # (id, file, old, new, reason, source)
def item(i, f, old, new, why, src): I.append((i, f, old, new, why, src))

# ---- B1 numeric mismatches
item("B1a", "reports/phase0_findings.md", "8 new cities = 12.07% of validation rows", f"8 new cities = {new_share}% of validation rows", f"touching-row count {int(float(spread['rows touching any of the 8 new cities']['n_rows'])):,} of {int(float(spread['ALL 12,000 rows']['n_rows'])):,}; src/split.py VAL_NEW_SHARE = {VAL_NEW_SHARE}", "p2c_e6a_prediction_spread.csv")
item("B1b", "docs/assumptions.md", "12.07% of rows involve 8 cities", f"{new_share}% of rows involve 8 cities", "same", "p2c_e6a_prediction_spread.csv")
item("B1c", "docs/experiment_log.md", "8 cities absent from train = 12.07% of rows", f"8 cities absent from train = {new_share}% of rows", "same", "p2c_e6a_prediction_spread.csv")
item("B1d", "reports/phase1_findings.md", "| new-city rows | 116.60 | 105.68 |", f"| new-city rows | {b3_new} | {best_new} |", f"double rounding: the 3-decimal table values {float(hl['B3']['new_MAE']):.3f} / {float(hl[[k for k in hl if k.startswith('BEST')][0]]['new_MAE']):.3f} were rounded again; full precision rounds to {b3_new} / {best_new}", "p1_headline_scores.csv")
item("B1e", "reports/phase2a_findings.md", "| new-city rows | 116.60 | 105.68 | 103.24 |", f"| new-city rows | {b3_new} | {best_new} | 103.24 |", "same (Phase 2A headline table repeats the Phase 1 columns)", "p1_headline_scores.csv")

# ---- B2 stale statements
item("B2a", "reports/phase2a_findings.md", "draws ±1 and ±2 sd (about −3.3% to +7.4% at k = 2) around the December line as a separate image",
     f"draws ±1 and ±2 sd (about −3.3% to +7.4% at k = 2) around the December line as a separate image {AP} SUPERSEDED: this skewed band was replaced in Phase 2C by the symmetric band ±1/±2 × RMS of the six rolling-origin level errors (RMS {rms}%; reports/tables/p2c_level_band.json, assumption A56)",
     "skewed Phase 2A band superseded in Phase 2C", "p2c_level_band.json")
item("B2b", "reports/phase2a_findings.md", "The level band (E1c) is the honest uncertainty: −3.3% to +7.4% at ±2 sd.",
     f"The level band (E1c) is the honest uncertainty: −3.3% to +7.4% at ±2 sd. {AP} SUPERSEDED: the band actually drawn is the symmetric Phase 2C band, ±2 × RMS = ±{f2(2 * float(rms))}% (RMS {rms}%), described as a historical 2-month persistence error, not a forecast interval.",
     "skewed Phase 2A band superseded in Phase 2C", "p2c_level_band.json")
item("B2c", "reports/phase2a_findings.md", "# Phase 2A findings (CANDIDATE: nothing here is final until the blind-rebuild check passes)",
     f"# Phase 2A findings (historical {AP}: these results were CANDIDATE when written; the blind-rebuild checks have since passed with notes and this model was frozen as candidate-final, which candidate-v3 supersedes; see README.md and docs/model_spec.md)", "stale status heading", "docs/assumptions.md A59-A62; README")
item("B2d", "reports/phase2a_findings.md", "8. All Phase 2A results are CANDIDATE: the blind-rebuild check of Phase 1 is separate and may change the incumbent.",
     f"8. All Phase 2A results are CANDIDATE: the blind-rebuild check of Phase 1 is separate and may change the incumbent. {AP} historical: the blind-rebuild checks have since passed with notes (assumptions A59-A62) and the model was frozen as candidate-final.", "stale status statement", "docs/assumptions.md A59-A62")
item("B2e", "docs/experiment_log.md", "| CANDIDATE; pending the blind-rebuild check |", f"| CANDIDATE; pending the blind-rebuild check {AP} blind-rebuild check passed with notes (assumptions A59-A62); frozen as candidate-final, superseded by candidate-v3 |", "E37 status", "docs/assumptions.md A59-A62")
item("B2f", "docs/experiment_log.md", "## Phase 2A decisions (hand-written; CANDIDATE until the blind-rebuild check;", f"## Phase 2A decisions (hand-written; CANDIDATE until the blind-rebuild check {AP} blind-rebuild checks since passed;", "stale heading", "docs/assumptions.md A59-A62")
item("B2g", "docs/assumptions.md", "## Phase 2A additions (all outputs are CANDIDATE until the blind-rebuild check passes)", f"## Phase 2A additions (all outputs were CANDIDATE until the blind-rebuild check passed {AP} blind-rebuild checks passed with notes, A59-A62)", "stale heading", "docs/assumptions.md A59-A62")
item("B2h", "reports/phase0_findings.md", "all positive (194.4 to 6,655.6)", f"all positive (194.4 to 6,655.6 at Phase 0) {AP} SUPERSEDED: the tracer files were refreshed in Phase 1; the current tracer range is {rng_val}", "stale tracer range", "outputs/validation_predictions.csv")
item("B2i", "reports/phase0_findings.md", "- Tracer December line is flat at $842.47 because B3 ignores date, so the chart is uninformative until MI enters the model.",
     f"- Tracer December line is flat at $842.47 because B3 ignores date, so the chart is uninformative until MI enters the model. {AP} SUPERSEDED: the tracer was refreshed in Phase 1 (day-of-week model); the current tracer December line is {rng_dec} with a weekly sawtooth.", "stale tracer December line", "outputs/december_chart_inputs.csv")
item("B2j", "docs/experiment_log.md", "December chart is a flat 842.47 (B3 does not use date)", f"December chart is a flat 842.47 (B3 does not use date) {AP} superseded: the tracer was refreshed in Phase 1, December line now {rng_dec}", "stale tracer December line", "outputs/december_chart_inputs.csv")

# ---- B3 wording
item("B2k", "docs/experiment_log.md", "| `src/final_model.py`, `scripts/predict.sh`, `scripts/run_all.sh` |", f"| `src/final_model.py`, `scripts/predict.sh`, `scripts/run_all.sh` {AP} (candidate-final's scripts, now `scripts/predict_candidate_final.sh` and `scripts/run_all_through_2c.sh`) |", "script renamed in the release branch", "scripts/")
item("B2l", "reports/phase2c_findings.md", "(predict.sh about 15 s instead of 2 s)", f"(predict.sh about 15 s instead of 2 s {AP}: candidate-final's `scripts/predict_candidate_final.sh`)", "script renamed in the release branch", "scripts/")
item("B3i-1", "reports/phase2a_findings.md", "5. The quarter-end evidence is strong (p = 0.008, six of six excesses positive) but December",
     f"5. The quarter-end evidence is post-hoc and suggestive, not strong {AP}: the triple (Mar, Jun, Sep) was ranked after the fact, p = 1/120 = {p_obs} unadjusted; selection-adjusted readings {p4} (selected among the 4 equally spaced triples) and {p20} (among 20); six of six excesses positive. The term is applied conservatively (lambda = 0.5, December Flatbed/Reefer only). December",
     "'strong' removed; post-hoc status stated", "p3b_a6_selection_adjusted_p.csv")
item("B3i-2", "reports/phase2a_findings.md", "permutation: {Mar, Jun, Sep} rank 1 of 120, p = 0.0083.", f"permutation: {{Mar, Jun, Sep}} rank 1 of 120, p = 0.0083 {AP} post-hoc triple, unadjusted (selection-adjusted readings {p4} and {p20}).", "p presented without its selection caveat", "p3b_a6_selection_adjusted_p.csv")
item("B3i-3", "reports/phase2a_findings.md", "**(d) Decision**: p ≤ 0.05 ✔;", f"**(d) Decision**: p ≤ 0.05 ✔ {AP} (applied to the unadjusted post-hoc p = 1/120; selection-adjusted readings {p4} and {p20});", "p <= 0.05 passed on an unadjusted p", "p3b_a6_selection_adjusted_p.csv")
item("B3i-4", "docs/experiment_log.md", "rank 1 of 120, S = 0.0228 vs second 0.0144, p = 0.0083", f"rank 1 of 120, S = 0.0228 vs second 0.0144, p = 0.0083 {AP} post-hoc triple, unadjusted; selection-adjusted readings {p4} and {p20}", "p presented without its selection caveat", "p3b_a6_selection_adjusted_p.csv")
item("B3ii", "reports/phase2c_findings.md", "| E6 F2a | **ADOPTED** | vs F1 mix -0.16 [-0.24, -0.10];",
     f"| E6 F2a | **ADOPTED** {AP} (it cuts an order dependence: a validation prediction of the unbagged candidate moves by about ${f2(spread['ALL 12,000 rows']['mean_pairwise_abs_change_usd'])} on average between two city orderings (n_init = 10), the bag of 20 by about ${bag_spread}; it is not a regional accuracy gain) | vs F1 mix -0.16 [-0.24, -0.10];",
     "bagging described as removing order dependence, not as a regional accuracy gain", "p2c_e6a_prediction_spread.csv")
LEGACY["B3ii"] = ["| E6 F2a | **ADOPTED** [corrected 3E] (it removes an order dependence, measured at about $0.44 mean absolute change per validation row between orderings; it is not a regional accuracy gain) | vs F1 mix -0.16 [-0.24, -0.10];"]
item("B3iii", "reports/phase1_findings.md", "| P1 day-of-week dummies | **KEEP** |", f"| P1 day-of-week dummies | **KEEP** {AP} (helps at 5 of 6 origins; it slightly hurts at R2, not significantly: Phase 3B ablation, docs/phase3c_findings.md section 4) |",
     "'helps at every rolling origin' is wrong", "p3b_a4_ablation_contribution_by_origin.csv")
item("B3iv-1", "docs/experiment_log.md", "| **Reject** (hurts; helps only new-city rows) |", f"| **Reject** (hurts; helps only new-city rows) {AP} QUALIFIED: holds only for in-sample residuals; with out-of-fold effects and nested early stopping a residual GBM helps (B2 vs candidate-final: mix {b2}; K5 vs C3b alone: mix {k5_vs_c3b}) |", "E33 'no residual structure' holds only in-sample", "p3c_d1_gbm_in_sample_vs_oof.csv; p3c_family_vs_R.csv")
item("B3iv-2", "reports/phase2a_findings.md", "6. Residual GBM rejection does not prove there is no structure; it shows a shallow, regularised GBM on in-sample residuals does not transfer through time.",
     f"6. Residual GBM rejection does not prove there is no structure; it shows a shallow, regularised GBM on in-sample residuals does not transfer through time. {AP} With out-of-fold effects a residual GBM does help (B2 vs candidate-final: mix {b2}).", "E33 qualification", "p3c_d1_gbm_in_sample_vs_oof.csv")
item("B3vi", "reports/phase1_findings.md", "3. **Outliers**: **T0, leave in, L2 loss**.", f"3. **Outliers**: **T0, leave in, L2 loss** {AP} (this rejects DROPPING rows, which moves the level; it does not reject down-weighting: C3b leaves the per-origin level errors within {v3_shift} pp, while dropping rows moves them by up to {t3_shift} pp; p3c_d1_t0_vs_weighting.csv).", "outlier rejection concerned dropping rows", "p3c_d1_t0_vs_weighting.csv")
item("B3v", "docs/p3c_open_questions.md", "above one for every model, so the earlier \"downward bias is rational\" reading was reversed.", f"above one for every model (candidate-v3: {m3['s_opt']}, gain {f2(m3['gain_vs_1'])} MAE), so the earlier \"downward bias is rational\" reading was reversed; the policy multiplier stays 1.0 as an owner decision.", "scale-sweep asymmetry reading reversed on the final model", "p3c_c4_optimal_multiplier.csv")

BANNER_V1 = ("> **Corrected in the release branch (Phase 3E).** Statements that were wrong, stale or imprecise are corrected in place and marked `[corrected 3E]`; "
             "the before/after text of every edit is in `docs/p3e_corrections_log.md`. Everything else in this file is unchanged.\n\n")
BANNER = ("> **Corrected in the release branch (Phase 3E).** Statements that were wrong, stale or imprecise are corrected in place and marked `[corrected 3E]`; "
          "the before/after text of every edit is in `docs/p3e_corrections_log.md`. Everything else in this file is unchanged. "
          "Script names: `scripts/predict.sh` now produces candidate-v3; the candidate-final scripts that older reports call `predict.sh` and `run_all.sh` are `scripts/predict_candidate_final.sh` and `scripts/run_all_through_2c.sh` (`scripts/run_all.sh` now runs every phase).\n\n")
BANNER_FILES = ["reports/phase0_findings.md", "reports/phase1_findings.md", "reports/phase2a_findings.md", "reports/phase2c_findings.md", "docs/experiment_log.md", "docs/assumptions.md"]

PRE_FILES = ["reports/phase2c_findings.md", "docs/phase3b_findings.md"]
# These two reports are REGENERATED from the tables (scripts/p2c_findings.py, scripts/p3b_findings.py); the Phase 3C banner at the top of each was added by hand, so it is restored from the start commit
# (the first paragraph of the file at BASE) whenever it is missing. Run this script after those generators (scripts/run_all.sh does).

BASE = "1a4671b"          # phase3c HEAD, the commit the release branch started from


def _git(*a):
    import subprocess
    r = subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True); return r.stdout if r.returncode == 0 else ""


def other_changes():
    """Changes that are not text substitutions in reports: script headers (B2), run_all coverage and log sanitising (B4), data naming (B5). Before = the text at BASE (git), after = the file now."""
    L = ["## Script headers, pipeline coverage, logs, data names", ""]
    def head(path, n, k=0): return "\n".join(_git("show", f"{BASE}:{path}").splitlines()[k:n])
    def now(path, n, k=0): return "\n".join((ROOT / path).read_text().splitlines()[k:n])
    L += ["### B2 / B4: `predict.sh` header (about 5 seconds vs measured)", "", "Before (`scripts/predict.sh` at the start of the release branch):", "", "```", head("scripts/predict.sh", 3, 1), "```", "",
          "After (candidate-final's script is now `scripts/predict_candidate_final.sh`; `scripts/predict.sh` is candidate-v3's):", "", "```", now("scripts/predict_candidate_final.sh", 4, 1), "```", "",
          "Measured: 14 s model / 15 s wall in `reports/logs/p2a_predict.log`; candidate-v3's script header cites `reports/tables/p3c_c3_runtime.md` (29 s).", "",
          "### B2: `run_all.sh` header (about 1 hour vs measured)", "", "Before:", "", "```", head("scripts/run_all.sh", 3, 1), "```", "", "After (the Phase 0-2C script is now `scripts/run_all_through_2c.sh`; `scripts/run_all.sh` runs every phase):", "", "```", now("scripts/run_all_through_2c.sh", 3, 1), "```", "",
          "Measured: 4,693 s in `reports/logs/run_all_runtime.log`; the full run_all.sh runtime is recorded in its header and in `reports/tables/p3e_c4_fresh_clone.md`.", "",
          "### B4: `p2c_findings.py` in the run", "", "`scripts/p2c_findings.py` (regenerates `reports/phase2c_findings.md`) was not part of `run_all.sh`; it is now called by `scripts/run_all_through_2c.sh`, and `scripts/p3e_corrections.py` (last step of `scripts/run_all.sh`) restores the Phase 3C banner and re-applies every correction above to the regenerated file.", "",
          "### B4: absolute paths in logs", "", "Logs that carried the path of the machine that produced them were rewritten by `scripts/sanitize_logs.sh` (prefix replaced by `<repo>` or `<home>`; run at the end of `scripts/run_all.sh`). Files changed:", ""]
    import re
    for p in sorted((ROOT / "reports" / "logs").glob("*.log")):
        t = p.read_text(errors="replace")
        if "<repo>" in t or "<home>" in t:
            ex = [l for l in t.splitlines() if "<repo>" in l or "<home>" in l][0]; L.append(f"* `reports/logs/{p.name}`: e.g. `{ex.strip()[:160]}` (before: the same line with an absolute `/Users/.../freight-rate-ml...` prefix)")
    L += ["", "The four logs named in the task (`p2a_december_band.log`, `p2c_december_band.log`, `pytest.log`, `tracer.log`) were rewritten this way; `p3b_a5.log`, `p3b_pytest.log` and `p3c_pytest.log` carried the same prefix and were rewritten too. `tests/test_p3e.py` fails if any log contains `/Users/`.", "",
          "### B4: references to authoring tools", "", "None found in any tracked text file (`tests/test_p3e.py` checks a list of names).", "",
          "### B4: pipeline defects found by the fresh-clone run (C4)", "",
          "* `scripts/p3b_findings.py` read the decision register's old scenario table from `../submission-private/decision_audit/scenarios.csv`, outside the repository: it fails on a clone elsewhere and its two quoted sentences changed whenever the private file was regenerated. The three numbers it quotes are now a tracked snapshot, `reports/tables/p3b_old_interpolated_scenarios.csv` (recovered from the committed text of `docs/phase3b_findings.md` by `scripts/p3e_snapshot_old_scenarios.py`); the regenerated report equals the committed one.",
          "* `scripts/p3b_b_gbm.py` needs CatBoost (challenger B1c); it was installed outside the virtualenv in Phase 3B and was not in `requirements.txt`, so a fresh-venv `run_all.sh` stopped there. `catboost==1.2.10` is now pinned in `requirements.txt` (candidate-v3 itself does not use it).",
          "* `docs/phase3b_findings.md` and `reports/phase2c_findings.md` are regenerated by scripts and lose the hand-added Phase 3C banner; `scripts/p3e_corrections.py` restores it (from the start commit) and re-applies the corrections, so a full run leaves the committed files unchanged.",
          "* `tests/conftest.py`: the one test that needs `reports/cache` is skipped, with the reason, when the cache does not exist yet.", "",
          "### B5: data file names", "", "The raw files are hyphenated; the code and the assessment README use underscores. `scripts/setup_data.sh <folder>` copies them to `data/` under the code's names and verifies `docs/data_checksums.sha256` (the checksums of the copies equal those of the originals). The README now documents it.", ""]
    return L

def p3f_section():
    cmpt = {r["model"]: r for r in rd("p2c_e6_spread_comparison.csv")}
    all_rows = [r for r in rd("p2c_e6a_prediction_spread.csv") if r["group"] == "ALL 12,000 rows"]
    by = {r["n_init"]: f2(r["mean_pairwise_abs_change_usd"]) for r in all_rows}
    return ["", "## Phase 3F corrections", "",
        "### A3: the bag's order dependence, $1.01 vs $0.44 (a bug in this script)", "",
        f"`reports/tables/p2c_e6a_prediction_spread.csv` holds the mean absolute change of a validation prediction between two random city orderings for the UNBAGGED candidate-final (a single KMeans partition per ordering) at three KMeans restart counts: n_init = 1: ${by['1']}, n_init = 10 (the candidate's own setting): ${by['10']}, n_init = 50: ${by['50']}. `reports/tables/p2c_e6_spread_comparison.csv` gives the bagged model's own residual spread (5 independent bags of 20): ${f2(cmpt['P2C_F2a (5 independent bags)']['mean_pairwise_abs_change_usd'])} for F2a.",
        f"* ${by['10']} = order dependence before bagging (the figure the README and Phase 2C use). * ${f2(cmpt['P2C_F2a (5 independent bags)']['mean_pairwise_abs_change_usd'])} = what is left after bagging. * ${by['50']} = the unbagged candidate with 50 KMeans restarts, which is NOT the shipped setting.",
        "The Phase 3E item B3ii read this table into a dict keyed by `group`, so the last row of each group (n_init = 50) overwrote the n_init = 10 row and the text said $0.44. B3ii now reads the n_init = 10 row and adds the bagged figure; the README overview says 'from about $1.01 to about $0.39'.", "",
        "### A1: K5 early stopping (verification, no change in meaning)", "",
        "`docs/model_spec.md` section 3.3 and G3 already described the code: `eval_metric=\"l2\"` is passed, LightGBM also evaluates the Huber objective's own metric, the early-stopping callback is the default (`first_metric_only=False`), so training stops when either metric has not improved for 50 rounds and `best_iteration_` is that of the metric that triggered the stop (with no stop within 800 rounds: the first metric, l2). Phase 3F checked this against LightGBM 4.7.0 directly (metric order `[l2, huber]`; a run whose huber metric stalled first returned huber's best iteration) and added `tests/test_p3f.py::test_early_stopping_metrics_and_iteration` so the statement is tested. The two sentences suggested by the round-3 rebuild that differ from the code are G2 (folds: the code draws independent integers) and G3 (the code watches l2 and huber, not Huber alone); both are marked in section 5 of the spec. The parameter register was regenerated and its machine check re-run (58 parameters, 58 stated, 0 missing, before and after).", ""]

def ensure_banners():
    """Phase 3C banners restored on regenerated reports, then the Phase 3E banner on every edited report (before any line number is logged)."""
    for f in PRE_FILES:
        p = ROOT / f; t = p.read_text(); b = _git("show", f"{BASE}:{f}"); b = (b.split("\n\n", 1)[0] + "\n\n") if b.startswith(">") else ""
        if b and not t.startswith(b): p.write_text(b + t)
    for f in BANNER_FILES:
        p = ROOT / f; t = p.read_text()
        if BANNER_V1 in t: t = t.replace(BANNER_V1, BANNER)
        if "Corrected in the release branch (Phase 3E)" not in t:
            head, sep, rest = t.partition("\n\n") if t.startswith(">") else ("", "", t)
            t = (head + sep + BANNER + rest) if head else BANNER + rest
        p.write_text(t)


def run():
    ensure_banners()
    log = ["# Phase 3E corrections log", "", "Generated by `scripts/p3e_corrections.py`. Past reports are corrected in place only for the items below; each edit is marked `[corrected 3E]` in the file and each edited file carries a banner. Numbers are read from the cited table or output by the script.", "",
           "| id | file | why | source |", "|---|---|---|---|"] + [f"| {i} | `{f}` | {w} | `{s}` |" for i, f, o, n, w, s in I] + ["", "## Before / after", ""]
    for i, f, old, new, why, src in I:
        p = ROOT / f; t = p.read_text()
        for wrong in LEGACY.get(i, []):    # text written by an earlier version of this script (Phase 3F repair)
            if wrong in t: p.write_text(t.replace(wrong, new)); t = p.read_text()
        if new in t:                       # checked FIRST: the new text usually contains the old text as its prefix, so 'old in t' alone would apply an edit twice
            assert t.count(new) == 1, (i, "new text not unique")
            state = "already applied"
        elif old in t:
            assert t.count(old) == 1, (i, "old text not unique")
            p.write_text(t.replace(old, new)); state = "applied"
        else: sys.exit(f"{i}: neither old nor new text found in {f}")
        ln = [k + 1 for k, l in enumerate(p.read_text().splitlines()) if new in l]
        log += [f"### {i}: `{f}`" + (f" line {ln[0]}" if ln else ""), "", "Before:", "", "> " + old.replace("\n", "\n> "), "", "After:", "", "> " + new.replace("\n", "\n> "), "", f"Reason: {why}. Source: `{src}`.", ""]
        print(i, state)
    log += other_changes()
    log += p3f_section()
    (ROOT / "docs" / "p3e_corrections_log.md").write_text("\n".join(log) + "\n")

if __name__ == "__main__":
    run()
