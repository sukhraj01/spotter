"""Phase 3F shared helpers: table access with one-row selection, and the numbers manifest (every number that reaches a document is registered with its source)."""
import csv, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; TAB = ROOT / "reports" / "tables"; FIG = ROOT / "reports" / "figures"
_cache = {}

def _overlay():
    """Unrounded values (scripts/p3h_precise_cells.py) for cells whose stored 3-decimal value ends in a half and would otherwise be rounded twice."""
    f = TAB / "p3h_precise_cells.json"
    return json.load(open(f)) if f.exists() else []

def table(name):
    if name not in _cache:
        with open(TAB / f"{name}.csv", newline="") as f: rows = list(csv.DictReader(f))
        for c in _overlay():
            if c["table"] != name: continue
            hit = [r for r in rows if all(str(r.get(k)) == str(v) or _eq(r.get(k), v) for k, v in c["where"].items())]
            if len(hit) == 1: assert abs(float(hit[0][c["col"]]) - c["value"]) < 6e-4, (name, c); hit[0][c["col"]] = repr(c["value"])
        _cache[name] = rows
    return _cache[name]

def _eq(a, b):
    if str(a) == str(b): return True
    try: return abs(float(a) - float(b)) < 1e-9
    except Exception: return False

def row(name, **where):
    rs = [r for r in table(name) if all(_eq(r.get(k), v) for k, v in where.items())]
    if len(rs) != 1: raise KeyError(f"{name} {where}: {len(rs)} rows match")
    return rs[0]

def cell(name, col, **where): return float(row(name, **where)[col])
def jload(name): return json.load(open(TAB / name))
