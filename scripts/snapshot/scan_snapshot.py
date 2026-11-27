"""Snapshot scan. usage: python scan_snapshot.py DEST CHECKSUM_FILE   (exit 1 on any hit)
Fails when the tree holds (1) a file byte-identical to one of the four raw assessment files; (2) a CSV/TSV whose header has a raw-data column
(load_id, posted_rate, quote_signal, market_index, pickup/delivery lat/lon) outside the allowed prediction files; (3) a JSON file holding records
with such keys; (4) a Markdown/text/log table whose header has such a column; (5) an assessment row id (TR-/TE-nnnnnn) in any text file outside the
allowed prediction files; plus files over 5 MB, absolute user paths and secret-like strings.
Allowed: outputs/**/ and docs/reference_outputs/*/ validation_predictions.csv (exactly load_id,predicted_rate) and december_chart_inputs.csv (no raw columns)."""
import csv, hashlib, io, json, os, re, sys
dest, chk = sys.argv[1], sys.argv[2]
RAWCOLS = {"load_id", "posted_rate", "quote_signal", "market_index", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"}
raw = {l.split()[0] for l in open(chk) if l.strip()}
ID = re.compile(r"\b(?:TR|TE)-\d{6}\b")
pat_path = re.compile(r"/Users/[A-Za-z][A-Za-z0-9_-]*/|/home/[a-z][a-z0-9_-]*/|C:\\\\Users\\\\[A-Za-z]")
pat_sec = re.compile(r"(api[_-]?key|secret|passwd|password|token)\s*[:=]\s*['\"][^'\"]{8,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY|ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}", re.I)
res = {k: [] for k in ["raw file (sha256)", "raw columns in a CSV/TSV header", "raw keys in JSON records", "raw columns in a table header", "assessment row ids", "files over 5 MB", "absolute user paths", "secret-like strings"]}
def allowed_pred(rel): return re.fullmatch(r"(?:outputs/(?:[^/]+/)?|docs/reference_outputs/[^/]+/)validation_predictions\.csv", rel) is not None
def allowed_dec(rel): return re.fullmatch(r"(?:outputs/(?:[^/]+/)?|docs/reference_outputs/[^/]+/)december_chart_inputs\.csv", rel) is not None
def json_hit(o):
    if isinstance(o, list):
        if sum(isinstance(x, dict) and bool(RAWCOLS & set(x)) for x in o) >= 2: return True
        return any(json_hit(x) for x in o)
    if isinstance(o, dict):
        for k, v in o.items():
            if k in RAWCOLS and isinstance(v, (list, dict)) and len(v) >= 5: return True
            if json_hit(v): return True
    return False
for r, _, fs in os.walk(dest):
    if ".git" in r.split(os.sep): continue
    for f in fs:
        p = os.path.join(r, f); rel = os.path.relpath(p, dest).replace(os.sep, "/"); b = open(p, "rb").read()
        if hashlib.sha256(b).hexdigest() in raw: res["raw file (sha256)"].append(rel)
        if len(b) > 5_000_000: res["files over 5 MB"].append(rel)
        if f.endswith((".png", ".pdf", ".pkl", ".npz", ".gz", ".zip")): continue
        t = b.decode("utf-8", "ignore")
        if pat_path.search(t): res["absolute user paths"].append(rel)
        if pat_sec.search(t): res["secret-like strings"].append(rel)
        if f.lower().endswith((".csv", ".tsv")):
            head = next(csv.reader(io.StringIO(t), delimiter="\t" if f.lower().endswith(".tsv") else ","), [])
            cols = {c.strip().strip('"') for c in head}
            if allowed_pred(rel):
                if head != ["load_id", "predicted_rate"]: res["raw columns in a CSV/TSV header"].append(rel + " (not exactly load_id,predicted_rate)")
                continue
            if cols & RAWCOLS and not allowed_dec(rel): res["raw columns in a CSV/TSV header"].append(rel + " " + str(sorted(cols & RAWCOLS)))
        elif f.lower().endswith(".json"):
            try:
                if json_hit(json.loads(t)): res["raw keys in JSON records"].append(rel)
            except ValueError: pass
        if allowed_pred(rel): continue
        lines = t.splitlines()
        for i in range(len(lines) - 1):                                   # markdown/log table: header row followed by a |---| separator row
            if lines[i].lstrip().startswith("|") and re.match(r"^\s*\|\s*:?-{2,}", lines[i + 1]):
                cells = {c.strip() for c in lines[i].strip().strip("|").split("|")}
                if cells & RAWCOLS: res["raw columns in a table header"].append(f"{rel}:{i+1} {sorted(cells & RAWCOLS)}"); break
        if ID.search(t): res["assessment row ids"].append(rel)
bad = False
for k, v in res.items():
    print(f"{k}: {v if v else 'none'}"); bad |= bool(v)
sys.exit(1 if bad else 0)
