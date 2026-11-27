"""Phase 3E: snapshot of the round-3 blind rebuild's own numbers (read, never edited) into the repository so that docs can cite them without the rebuild folder:
reports/tables/p3e_audit3_status.json (verbatim copy of audit3_status.json) and reports/tables/p3e_audit3_reading_table.csv (the reading table of AUDIT3_AMBIGUITIES.md section C, parsed).
Usage: python scripts/p3e_audit3_snapshot.py [AUDIT_DIR]   (default ../freight-rate-audit). That folder is only read."""
import json, re, shutil, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]; A = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "freight-rate-audit"
TAB = ROOT / "reports" / "tables"
shutil.copyfile(A / "audit3_status.json", TAB / "p3e_audit3_status.json")
txt = (A / "AUDIT3_AMBIGUITIES.md").read_text(); sec = txt.split("## C.")[1].split("## D.")[0]
rows = [l for l in sec.splitlines() if l.startswith("|")]
hdr = [c.strip() for c in rows[0].strip("|").split("|")]
body = [[c.strip() for c in r.strip("|").split("|")] for r in rows[2:]]
df = pd.DataFrame(body, columns=hdr); df.to_csv(TAB / "p3e_audit3_reading_table.csv", index=False); print(df.to_string())
