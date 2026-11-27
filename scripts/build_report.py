"""Builds submission/report.pdf: the validation / split report with the fixed December chart (main body) and an evidence appendix (one proof panel per finding).

OPTIONAL DEPENDENCIES (not part of the model; NOT in requirements.txt): reportlab and pypdf, plus matplotlib/numpy which requirements.txt already pins.
    python3 -m venv .venv-report && .venv-report/bin/pip install reportlab==4.2.5 pypdf==5.1.0 matplotlib==3.11.2 numpy==2.5.5
    .venv-report/bin/python scripts/build_report.py --out ../submission/report.pdf
Every number in the report is read from reports/tables/*.csv|json, outputs/candidate_v3/*.csv or raw-data facts (reports/tables/p3f_data_facts.csv) through the helpers below, which register
each printed number with its source in reports/tables/p3f_numbers_manifest.csv; scripts/check_report.py re-reads the PDF and confirms every registered number appears in its text.
No model is run here."""
import argparse, csv, datetime, hashlib, json, math, os, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _p3fcommon import ROOT, TAB, FIG, table, row, cell, jload
import matplotlib; matplotlib.use("Agg")
import matplotlib.dates, matplotlib.text
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (CondPageBreak, BaseDocTemplate, Flowable, Frame, Image, KeepTogether, PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle)

# ------------------------------------------------------------------ fonts (DejaVu ships with matplotlib: full Unicode, no system dependency)
FD = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
for nm, fn in (("DV", "DejaVuSans.ttf"), ("DV-B", "DejaVuSans-Bold.ttf"), ("DV-I", "DejaVuSans-Oblique.ttf"), ("DVM", "DejaVuSansMono.ttf")): pdfmetrics.registerFont(TTFont(nm, str(FD / fn)))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-B")

# ------------------------------------------------------------------ numbers registry
USED = {}                      # printed text -> record (a number may be printed several times; one record per (text, key))
RAW = {}                       # printed text -> list of (unrounded value as read from the cell, format): used by the double-rounding scan
HALF = []                      # printed text of every cell that could not be rounded safely and is printed at one more decimal (see _fmt)
EXACT_TABLES = {"g2_flag_counts"}   # cells that are exact ratios of counts (e.g. 300/48000), so a stored trailing 5 is a true half
def _fmt(v, f, exact=False):
    """Round ONCE, half-up, from the value as read from its cell (never from an already-rounded string).
    A stored cell with exactly one more decimal than printed and ending in 5 (e.g. 116.595 printed at 2 decimals) cannot be rounded correctly: the unrounded value may lie on either
    side of the half. Unless the cell is an exact ratio of counts or the unrounded value was recomputed (scripts/p3h_precise_cells.py, headline tables written at 6 decimals),
    such a cell is printed at its stored precision (one more decimal), i.e. not rounded at all."""
    from decimal import Decimal, ROUND_HALF_UP
    pct = f.endswith("%"); f0 = f; f = f.rstrip("%")
    m = re.fullmatch(r"([+,]*)\.(\d+)f", f); assert m, f
    p = int(m.group(2)); raw = repr(float(v)); mm = re.fullmatch(r"-?\d+\.(\d+)", raw)
    if not exact and mm and len(mm.group(1)) == p + 1 and mm.group(1)[-1] == "5": p += 1; HALF.append(raw)
    q = Decimal(1).scaleb(-p); d = Decimal(raw).quantize(q, rounding=ROUND_HALF_UP)
    s = format(d, f"{'+' if '+' in m.group(1) else ''}{',' if ',' in m.group(1) else ''}.{p}f")
    RAW.setdefault(s + ("%" if pct else ""), []).append((raw, f0))
    return s + ("%" if pct else "")
def reg(text, key, source, locator="", formula=""): USED[(text, key)] = dict(text=text, key=key, source=source, locator=locator, formula=formula); return text
def T(tab, col, f=".2f", **w):
    v = cell(tab, col, **w); return reg(_fmt(v, f, exact=tab in EXACT_TABLES), f"{tab}|{col}|{json.dumps(w, sort_keys=True)}|{f}", f"reports/tables/{tab}.csv", f"{json.dumps(w, sort_keys=True)} [{col}]")
def CI(tab, d, lo, hi, f="+.2f", **w): return f"{T(tab, d, f, **w)} [{T(tab, lo, f, **w)}, {T(tab, hi, f, **w)}]"
DF = {r["key"]: r["value"] for r in table("p3f_data_facts")}
def D(key, f=None):
    v = DF[key]
    txt = _fmt(float(v), f) if f else v
    return reg(txt, f"p3f_data_facts|{key}|{f}", "reports/tables/p3f_data_facts.csv", key)
def X(value, f, formula, *sources, key=None):
    return reg(_fmt(value, f), key or formula, "; ".join(sources), formula=formula)
def EV(id_, col="estimate", f=".2f"):
    v = float(row("p3f_evidence", id=id_)[col]); return reg(_fmt(v, f), f"p3f_evidence|{id_}|{col}|{f}", "reports/tables/p3f_evidence.csv", f"id={id_} [{col}]")
EVR = {r["id"]: r for r in table("p3f_evidence")}
SER = jload("p3f_evidence_series.json")
def SV(id_, label, col="est", f=".2f"):
    s = [x for x in SER[id_] if x["label"] == label][0]; v = float(s[col]); return reg(_fmt(v, f), f"p3f_evidence_series|{id_}|{label}|{col}|{f}", "reports/tables/p3f_evidence_series.json", f"{id_}/{label}[{col}]")

def SC(id_, label, f="+.2f"):
    s = [x for x in SER[id_] if x["label"] == label][0]; k = f"p3f_evidence_series|{id_}|{label}"; src = "reports/tables/p3f_evidence_series.json"
    return f"{reg(_fmt(float(s['est']), f), k + '|est|' + f, src, id_ + '/' + label)} [{reg(_fmt(float(s['lo']), f), k + '|lo|' + f, src, id_ + '/' + label)}, {reg(_fmt(float(s['hi']), f), k + '|hi|' + f, src, id_ + '/' + label)}]"
AUDIT = jload("p3e_audit3_status.json")
def AUD(path, f=".0f"):
    v = AUDIT
    for k in path: v = v[k]
    return reg(_fmt(float(v), f), "p3e_audit3_status|" + "/".join(path) + "|" + f, "reports/tables/p3e_audit3_status.json", "/".join(path))

# ------------------------------------------------------------------ styles
BODY = ParagraphStyle("b", fontName="DV", fontSize=8.1, leading=10.3, spaceAfter=3.2, alignment=TA_LEFT)
SM = ParagraphStyle("sm", parent=BODY, fontSize=7.0, leading=8.7, spaceAfter=1.5)
TINY = ParagraphStyle("tiny", parent=BODY, fontSize=6.3, leading=7.6, spaceAfter=0)
H1 = ParagraphStyle("h1", parent=BODY, fontName="DV-B", fontSize=11.2, leading=13.5, spaceBefore=6, spaceAfter=3, textColor=colors.HexColor("#14405a"))
H2 = ParagraphStyle("h2", parent=BODY, fontName="DV-B", fontSize=8.8, leading=11, spaceBefore=4, spaceAfter=2, textColor=colors.HexColor("#14405a"))
TITLE = ParagraphStyle("t", parent=BODY, fontName="DV-B", fontSize=16, leading=19, spaceAfter=2, textColor=colors.HexColor("#14405a"))
BUL = ParagraphStyle("bul", parent=BODY, leftIndent=9, bulletIndent=0, spaceAfter=2)
CELL = ParagraphStyle("c", parent=BODY, fontSize=7.0, leading=8.6, spaceAfter=0)
CELLB = ParagraphStyle("cb", parent=CELL, fontName="DV-B")
CODE = ParagraphStyle("code", parent=BODY, fontName="DVM", fontSize=6.9, leading=8.4, spaceAfter=1.5, leftIndent=6)
P = lambda t, s=BODY: Paragraph(t, s)
B = lambda t: Paragraph(t, BUL, bulletText="•")
def tbl(data, widths, head=True, style=None, size=CELL, zebra=True):
    rows = [[c if not isinstance(c, str) else Paragraph(c, CELLB if (head and i == 0) else size) for c in r] for i, r in enumerate(data)]
    t = Table(rows, colWidths=widths, repeatRows=1 if head else 0)
    st = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3), ("TOPPADDING", (0, 0), (-1, -1), 1.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6),
          ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor("#14405a")), ("LINEBELOW", (0, -1), (-1, -1), 0.4, colors.HexColor("#999999"))]
    if head: st.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e6eef3")))
    if zebra: st += [("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f7f9fa")) for i in range(2, len(rows), 2)]
    t.setStyle(TableStyle(st + (style or []))); return t

# ------------------------------------------------------------------ figures
PF = FIG / "p3f_report"; PF.mkdir(parents=True, exist_ok=True)
C0, C1, C2 = "#1f6f8b", "#9aa5b1", "#c0504d"
def _clean(ax):
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=7); ax.xaxis.label.set_size(7.5); ax.yaxis.label.set_size(7.5)
def _fit_xlabel(fig, ax, xlabel):
    """Sets the x-label. When the axes are narrow (long y tick labels) the label is centred on the FIGURE instead of the axes so that it is not cut off; only a label wider than the figure is wrapped
    (and the figure made taller by the extra lines)."""
    import textwrap
    w0, h0 = fig.get_size_inches(); ax.set_xlabel(xlabel); fig.tight_layout(pad=0.3)
    def centre():
        pos = ax.get_position(); ax.xaxis.label.set_x((0.5 - pos.x0) / pos.width)
    def clipped():
        fig.canvas.draw(); bb = ax.xaxis.label.get_window_extent(); return bb.x0 < 8 or bb.x1 > fig.bbox.x1 - 8
    fig.canvas.draw()
    if clipped(): centre()
    chars = len(xlabel)
    while clipped() and chars > 10:
        chars = int(chars * 0.8); lines = textwrap.wrap(xlabel, chars); ax.set_xlabel("\n".join(lines)); fig.set_size_inches(w0, h0 + 0.115 * (len(lines) - 1)); fig.tight_layout(pad=0.3); centre()
def forest(series, path, xlabel, zero=True, w=3.7, h=None):
    n = len(series); h = h or max(1.15, 0.27 * n + 0.62)
    fig, ax = plt.subplots(figsize=(w, h)); ys = np.arange(n)[::-1]
    for y, s in zip(ys, series):
        e = s["est"]; lo, hi = s.get("lo"), s.get("hi")
        if lo is not None and hi is not None and not (isinstance(lo, float) and math.isnan(lo)): ax.plot([lo, hi], [y, y], color=C0, lw=1.6); ax.plot([e], [y], "o", color=C2 if (zero and lo <= 0 <= hi) else C0, ms=4.5)
        else: ax.plot([e], [y], "o", color=C0, ms=4.5)
    ax.set_yticks(ys); ax.set_yticklabels([s["label"] for s in series], fontsize=6.6)
    if zero: ax.axvline(0, color="#444", lw=.8)
    _clean(ax); ax.margins(y=0.25); _fit_xlabel(fig, ax, xlabel); fig.savefig(path, dpi=200); plt.close(fig)
def bars(series, path, xlabel, fmt="{:.3f}", w=3.7, color=C0):
    n = len(series); fig, ax = plt.subplots(figsize=(w, max(1.1, 0.3 * n + 0.55))); ys = np.arange(n)[::-1]
    ax.barh(ys, [s["est"] for s in series], color=color, height=0.6)
    for y, s in zip(ys, series): ax.text(s["est"], y, " " + fmt.format(s["est"]), va="center", fontsize=6.6)
    ax.set_yticks(ys); ax.set_yticklabels([s["label"] for s in series], fontsize=6.6); _clean(ax); ax.margins(x=0.18); _fit_xlabel(fig, ax, xlabel); fig.savefig(path, dpi=200); plt.close(fig)
def architecture(path):
    fig, ax = plt.subplots(figsize=(7.6, 3.5)); ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis("off")
    def box(x, y, w, h, t, fc="#e6eef3", ec="#14405a", fs=6.2, bold=False):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=fc, ec=ec, lw=0.9)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, linespacing=1.25, fontweight="bold" if bold else "normal")
    def arr(x1, y1, x2, y2, c="#14405a"): ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=c, lw=0.9))
    box(0.5, 30, 17, 15, "load features\ndistance\nequipment\nweight (+ 3 flags)\ndate -> weekday\ncities, coordinates", fc="#fff6e0", ec="#a67c00")
    box(21, 30, 19, 15, "1. ridge on log rate\n16 columns:\nlog distance, equipment,\ndistance terms, weight,\nflags, day-of-week")
    box(44, 30, 20, 15, "2. shrunk city + lane\neffects, region prior\n(KMeans, k = 6);\nunseen city -> region mean;\nbag of 20 partitions")
    box(68, 30, 15, 15, "3. LightGBM (Huber)\non out-of-fold\nresiduals;\n13 inputs; nested\ntime CV")
    box(86, 30, 13.5, 15, "4. December\nFlatbed/Reefer:\nx exp(0.5 x\nquarter-end\npremium)")
    box(21, 12, 19, 12, "outlier weights\nHuber-style, c = 1.345:\ndown-weight, never drop", fc="#f3e9e9", ec="#c0504d")
    box(44, 12, 20, 12, "December chart level:\ntraining level\n(persistence) + weekday", fc="#e8f3ea", ec="#3b7a4a")
    box(68, 12, 31.5, 12, "log-prediction = log(bag mean) + GBM correction\n(+ quarter-end term), exp -> predicted_rate", fc="#e8f3ea", ec="#3b7a4a")
    box(0.5, 0.5, 99, 7.5, "Validation: time-forward origins R1-R6, city holdout, 88/12 validation mix, paired week-block bootstrap;\nevery tuning choice is made inside the training window of each fit (nested time CV)", fc="#f4f4f4", ec="#888888", fs=6.0)
    arr(17.5, 37.5, 21, 37.5); arr(40, 37.5, 44, 37.5); arr(64, 37.5, 68, 37.5); arr(83, 37.5, 86, 37.5); arr(30.5, 24, 30.5, 30, "#c0504d"); arr(40, 21, 44, 33, "#c0504d")
    arr(75.5, 30, 75.5, 24); arr(92.5, 30, 92.5, 24); arr(64, 18, 68, 18, "#3b7a4a")
    fig.tight_layout(pad=0.2); fig.savefig(path, dpi=220); plt.close(fig)

# ------------------------------------------------------------------ panel figures (one per evidence id)
EXISTING = {"E05": FIG / "g4_quote_signal.png", "E07": FIG / "p3f_b2_city_shrinkage.png", "E13": FIG / "p3f_b1_random_vs_forward.png"}
PFMT = {"E06a": ".3f", "E06b": ".3f", "E15": ".1f", "E19": "+.2f", "E20": "+.2f"}
def panel_figure(id_):
    if id_ in EXISTING: return EXISTING[id_], None
    s = SER.get(id_); p = PF / f"{id_}.png"; xl = EVR[id_]["metric"]; xl = xl if len(xl) <= 58 else xl[:58].rsplit(" ", 1)[0].rstrip(",(")
    xl = {"E12": "MAE difference ($, recency - expanding)", "E18": "MAE difference ($, with - without)"}.get(id_, xl)        # the scope is in the panel's test line
    if id_ == "E06a": bars(s, p, "fraction of all rows / of error")
    elif id_ == "E06b": forest(s, p, "AUC (0.5 = no signal)", zero=False); 
    elif id_ == "E15": bars(s, p, "MAE ($)", fmt="{:.1f}")
    elif id_ == "E19": bars(s, p, "signed level error of 2-month persistence (%)", fmt="{:+.2f}", color=C0)
    elif id_ == "E14":
        ser = [dict(label=f"{t} drop/loss variant, RMSE", est=cell("p2a_e1a_rule_check", "RMSE_diff", treatment=t, scope="common"), lo=cell("p2a_e1a_rule_check", "RMSE_lo", treatment=t, scope="common"), hi=cell("p2a_e1a_rule_check", "RMSE_hi", treatment=t, scope="common")) for t in ("T1", "T2", "T3", "T4")]
        forest(ser, p, "RMSE difference vs keeping all rows ($), common"); SER[id_] = ser
    elif id_ == "E20":
        rr = [r for r in table("p3c_c4_edge_over_b3") if r["scope"] == "common" and r["labels"] == "all rows"]; xs = [float(r["level_error_pct"]) for r in rr]
        fig, ax = plt.subplots(figsize=(3.7, 1.7)); ax.plot(xs, [float(r["B3_MAE"]) for r in rr], "o-", color=C1, ms=3, label="B3"); ax.plot(xs, [float(r["V3_MAE"]) for r in rr], "o-", color=C0, ms=3, label="candidate-v3")
        ax.set_xlabel("imposed level error (%)"); ax.set_ylabel("MAE ($), common"); ax.legend(frameon=False, fontsize=6.5); _clean(ax); fig.tight_layout(pad=0.3); fig.savefig(p, dpi=200); plt.close(fig)
    elif id_ == "E22":
        st = jload("p3e_audit3_status.json"); ser = [dict(label="candidate-final: max |diff|", est=st["layer_exactness"]["candidate_final_vs_outputs_candidate_max_abs_usd"]), dict(label="C3b: max |diff|", est=st["layer_exactness"]["C3b_vs_outputs_candidate_v2_max_abs_usd"]),
               dict(label="K5 layer: mean |diff|", est=st["prediction_diff_vs_candidate_v3"]["mean_abs_usd"]), dict(label="K5 layer: max |diff|", est=st["layer_exactness"]["K5_vs_outputs_candidate_v3_max_abs_usd"])]
        bars(ser, p, "rebuild minus shipped prediction ($)", fmt="{:.2f}"); SER[id_] = ser
    else: forest(s, p, xl)
    return p, SER.get(id_)

# ------------------------------------------------------------------ document scaffolding
PAGES = {}                       # anchor -> page number (filled by the first pass)
ATOP = set()                     # section anchors that sit at the very top of their page (kept across passes)
class Anchor(Flowable):
    """Zero-size marker: records the page of `name`, defines the PDF destination `name` (internal links) and, with `outline=(title, level)`, a bookmark."""
    def __init__(self, name, store, outline=None): super().__init__(); self.name, self.store, self.outline = name, store, outline; self.width = self.height = 0
    def draw(self):
        self.store[self.name] = self.canv.getPageNumber(); self.canv.bookmarkPage(self.name)
        (ATOP.add if self.canv.absolutePosition(0, 0)[1] >= letter[1] - 0.55 * inch - 0.45 * inch else ATOP.discard)(self.name)   # first block on its page?
        if self.outline: self.canv.addOutlineEntry(self.outline[0], self.name, self.outline[1], 0)
    def wrap(self, aw, ah): return 0, 0
class Foot:
    """Running header (section name) on every page, footer with the title, a 'back to contents' link on the main pages and the page number."""
    def __init__(self, title, pg=None): self.title, self.pg = title, pg if pg is not None else {}
    def section(self, page):
        pg = self.pg
        if "appendix" not in pg: return None
        if page >= pg["appendix"]: return "Appendix: claim index, moved tables and full text, proof panels"
        st = [(pg[k], k) for k in SEC_NAMES if k in pg]; on = [k for p, k in st if p == page]; before = [k for p, k in st if p < page]
        k = on[0] if on and (on[0] in ATOP or not before) else (before[-1] if before else None); return SEC_NAMES[k] if k else None   # section of the FIRST content block on the page
    def __call__(self, canv, doc):
        canv.saveState(); canv.setFillColor(colors.HexColor("#555555")); L, R = 0.65 * inch, letter[0] - 0.65 * inch
        sec = self.section(doc.page); canv.setFont("DV", 9)
        if sec: canv.drawString(L, letter[1] - 0.36 * inch, sec)
        canv.drawString(L, 0.38 * inch, self.title); canv.drawRightString(R, 0.38 * inch, f"page {doc.page}")
        if self.pg.get("appendix") and doc.page < self.pg["appendix"]:
            x = canv.stringWidth(self.title, "DV", 9) + L + 0.35 * inch; lab = "back to contents (p.1)"; canv.setFillColor(colors.HexColor("#2a78d6")); canv.drawString(x, 0.38 * inch, lab)
            canv.linkRect("", "contents", (x, 0.34 * inch, x + canv.stringWidth(lab, "DV", 9), 0.38 * inch + 9), relative=0, thickness=0)
        canv.restoreState()
def panel(id_, pagestore):
    r = EVR[id_]; fig, ser = panel_figure(id_); f = PFMT.get(id_, ".2f")
    iw = 3.55 * inch
    from PIL import Image as PI
    w0, h0 = PI.open(fig).size; ih = min(iw * h0 / w0, 2.05 * inch); iw2 = ih * w0 / h0 if ih < iw * h0 / w0 else iw
    img = Image(str(fig), width=iw2, height=ih)
    if ser is None: ser = SER.get(id_)
    rows = [[Paragraph("estimate / series", CELLB), Paragraph("value [95% CI]", CELLB)]]
    for s in (ser or [])[:9]:
        lab = s["label"]; v = float(s["est"]); lo, hi = s.get("lo"), s.get("hi")
        key = f"p3f_evidence_series|{id_}|{lab}"
        tx = reg(_fmt(v, f), key + f"|est|{f}", "reports/tables/p3f_evidence_series.json (built from " + r["source_table"] + ")", f"{id_}/{lab}")
        if lo is not None and hi is not None and not (isinstance(lo, float) and math.isnan(lo)) and not (lo == 0 == hi and "reference" in lab):
            tx += f" [{reg(_fmt(float(lo), f), key + f'|lo|{f}', 'reports/tables/p3f_evidence_series.json', f'{id_}/{lab}')}, {reg(_fmt(float(hi), f), key + f'|hi|{f}', 'reports/tables/p3f_evidence_series.json', f'{id_}/{lab}')}]"
        rows.append([Paragraph(lab, CELL), Paragraph(tx, CELL)])
    nums = Table(rows, colWidths=[2.0 * inch, 1.5 * inch]); nums.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, 0), .4, colors.grey), ("TOPPADDING", (0, 0), (-1, -1), 1), ("BOTTOMPADDING", (0, 0), (-1, -1), 1), ("LEFTPADDING", (0, 0), (-1, -1), 2)])) if len(rows) > 1 else Spacer(1, 1)
    est = "" if r["estimate"] in ("nan", "") else f"estimate {reg(_fmt(float(r['estimate']), f), f'p3f_evidence|{id_}|estimate|{f}', 'reports/tables/p3f_evidence.csv', id_)}"
    right = [nums, Spacer(1, 2), Paragraph(f"<b>Rule.</b> {r['rule']}", SM), Paragraph(f"<b>Verdict.</b> {r['verdict']}", SM)]
    head = [[Paragraph(f"<b>{id_} · {r['finding']}</b>: {r['claim']}", CELL), ""], [Paragraph(f"<b>Test ({r['scope_origins']}).</b> {r['test_design']}", SM), ""]]
    sty = [("SPAN", (0, 0), (1, 0)), ("SPAN", (0, 1), (1, 1)), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e6eef3")), ("BOX", (0, 0), (-1, -1), .6, colors.HexColor("#14405a")), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
    if id_ in EXISTING and w0 / h0 > 2.2:                  # wide figure: full width above the numbers
        fw = 7.1 * inch; img = Image(str(fig), width=fw, height=min(fw * h0 / w0, 2.2 * inch))
        box = Table(head + [[img, ""], [nums, right[2:]]], colWidths=[3.6 * inch, 3.65 * inch], style=TableStyle(sty + [("SPAN", (0, 2), (1, 2))]))
    else:
        box = Table(head + [[img, right]], colWidths=[3.6 * inch, 3.65 * inch], style=TableStyle(sty))
    cap = []
    if r["proof_status"] != "full" or r["caveat"]: cap = [Paragraph(f"<b>{'Partial proof. ' if r['proof_status'] != 'full' else 'Note. '}</b>{r['caveat']}", TINY)]
    return KeepTogether([Anchor(id_, pagestore, (f"{id_} · {r['finding']}", 1)), box] + cap + [Spacer(1, 5)])

# ------------------------------------------------------------------ constants read from the source files
def const(path, name, cast=float):
    import re
    m = re.search(rf"^{name}\s*=\s*([0-9.]+)", (ROOT / path).read_text(), re.M); v = cast(m.group(1)); return v
def CONST(path, name, f=".0f", cast=float): return reg(_fmt(const(path, name, cast), f), f"{path}|{name}", path, name)
HP = lambda col, f, **w: T("p3f_headline_paired", col, f, subset="all", metric="MAE", **w)
HS = lambda col, model, f=".2f": T("p3f_headline_scores", col, f, model=model)
def HCI(a, b, scope, f="+.2f"): return CI("p3f_headline_paired", "diff", "lo", "hi", f, model=a, ref=b, scope=scope, subset="all", metric="MAE")
RV = lambda c, s, col="estimate", f=".2f": T("p3f_b1_random_vs_forward", col, f, scope=s, contrast=c)
RVCI = lambda c, s, f="+.2f": CI("p3f_b1_random_vs_forward", "estimate", "lo", "hi", f, scope=s, contrast=c)
FI = lambda item: row("p3e_final_fit_info", item=item)["value"]
def SHA(path):
    for l in (ROOT / "docs" / "recorded_hashes.sha256").read_text().splitlines():
        h, _, f = l.partition("  ")
        if f.strip().lstrip("*") == path: return reg(h, "docs/recorded_hashes.sha256|" + path, "docs/recorded_hashes.sha256", path)
    raise KeyError(path)
NEARKM = [float(r['km1']) for r in table('p4_new_validation_cities') if r['city'] not in ('Allentown', 'Laredo')]
def SPECNUM(tok, pattern, key):
    import re
    assert re.search(pattern, (ROOT / "docs" / "model_spec.md").read_text()), (tok, pattern)
    return reg(tok, "docs/model_spec.md|" + key, "docs/model_spec.md", pattern)
def dec_series():
    r = list(csv.DictReader(open(ROOT / "outputs" / "candidate_v3" / "december_chart_inputs.csv"))); return [float(x["predicted_rate"]) for x in r]

# ------------------------------------------------------------------ Phase 3I: "What the data shows" (section 2) and its proof panels D1-D5
# Every number comes from reports/tables/p3i_*.csv (scripts/p3i_data_findings.py, raw data only), p3f_b2_*.json/csv or g5_* tables, through the registering helpers.
KVT = lambda tab, key, f=".2f": T(tab, "value", f, key=key)
B2S = jload("p3f_b2_summary.json")
def B2V(key, f=".4f"): return reg(_fmt(float(B2S[key]), f), f"p3f_b2_summary|{key}|{f}", "reports/tables/p3f_b2_summary.json", key)
def EVC(id_, col, f=".2f"): return reg(_fmt(float(row("p3f_evidence", id=id_)[col]), f), f"p3f_evidence|{id_}|{col}|{f}", "reports/tables/p3f_evidence.csv", f"id={id_} [{col}]")
def EVCI(id_, f=".2f"): return f"{EVC(id_, 'estimate', f)} [{EVC(id_, 'ci_lo', f)}, {EVC(id_, 'ci_hi', f)}]"
assert all(float(r['val_max_abs_diff']) == 0 == float(r['dec_max_abs_diff']) for r in table('p3k_environment_check')), 'section 9 says the environments reproduced the recorded files exactly'
DPANELS = ["D1", "D2", "D3", "D4", "D5"]
DNAMES = {"D1": "rate, distance and equipment", "D2": "weekly pattern", "D3": "market_index by date", "D4": "train-versus-validation shift", "D5": "the December chart lane"}
RPM = lambda eq, b: T("p3i_rpm_equip_band", "median_rpm", ".2f", equipment=eq, band_miles=b)

def fig_d1(path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 1.95)); bl = ["up to 300", "300-500", "500-800", "800-1,200", "1,200-2,000", "over 2,000"]
    for eq, c in (("Dry Van", C0), ("Flatbed", "#6b9fb5"), ("Reefer", C2)):
        a.plot(range(6), [cell("p3i_rpm_equip_band", "median_rpm", equipment=eq, band_miles=x) for x in bl], "o-", ms=3, color=c, label=eq)
    a.set_xticks(range(6)); a.set_xticklabels(bl, fontsize=5.8, rotation=25, ha="right"); a.set_xlabel("distance band (miles)"); a.set_ylabel("median rate per mile ($)"); a.legend(frameon=False, fontsize=6.3); _clean(a)
    rows = table("p3i_loglog_bins"); x = [float(r["mean_log_distance"]) for r in rows]; lin = np.array([float(r["linear_fit"]) for r in rows]); y = np.array([float(r["mean_adj_log_rate"]) for r in rows]); q = np.array([float(r["quadratic_fit"]) for r in rows])
    b.plot(x, 100 * (y - lin), "o", color=C0, ms=3.5, label="binned data minus straight line"); b.plot(x, 100 * (q - lin), "-", color=C2, lw=1.3, label="squared-log-distance fit minus straight line"); b.axhline(0, color="#444", lw=.7)
    b.set_xlabel("log distance (20 equal-count bins)"); b.set_ylabel("departure from straight\nlog-log line (%)"); b.legend(frameon=False, fontsize=5.8, loc="upper center"); _clean(b); fig.tight_layout(pad=0.3); fig.savefig(path, dpi=200); plt.close(fig)
def fig_d2(path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 1.7)); rows = table("p3i_weekday"); dd = [r["weekday"] for r in rows]; e = np.array([float(r["rate_effect_pct_vs_mon"]) for r in rows]); lo = np.array([float(r["lo"]) for r in rows]); hi = np.array([float(r["hi"]) for r in rows])
    a.errorbar(range(7), e, yerr=[e - lo, hi - e], fmt="o", color=C0, ms=4, lw=1.4, capsize=2); a.axhline(0, color="#444", lw=.7); a.set_xticks(range(7)); a.set_xticklabels(dd, fontsize=6.5); a.set_ylabel("rate vs Monday, same week (%)"); a.set_title("rate", fontsize=7.5); _clean(a)
    b.plot(range(7), [float(r["mi_dev_train"]) for r in rows], "o-", ms=3.5, color=C0, label="training"); b.plot(range(7), [float(r["mi_dev_val"]) for r in rows], "s--", ms=3.5, color=C2, label="validation"); b.axhline(0, color="#444", lw=.7)
    b.set_xticks(range(7)); b.set_xticklabels(dd, fontsize=6.5); b.set_ylabel("market_index vs its week mean"); b.set_title("market_index", fontsize=7.5); b.legend(frameon=False, fontsize=6.3); _clean(b); fig.tight_layout(pad=0.3); fig.savefig(path, dpi=200); plt.close(fig)
def fig_d3(path):
    fig, ax = plt.subplots(figsize=(3.7, 1.75)); rows = table("p3i_mi_daily")
    for nm, c in (("train", C0), ("validation", C2)):
        r = [x for x in rows if x["file"] == nm]; ax.plot([np.datetime64(x["date"]) for x in r], [float(x["mean_market_index"]) for x in r], "-", lw=0.9, color=c, label=nm)
    ax.axhline(cell("p3i_mi_summary", "value", key="train_daily_mean_mean"), color="#444", lw=.7, ls=":"); ax.set_ylabel("daily mean market_index"); ax.legend(frameon=False, fontsize=6.3, loc="upper right"); ax.tick_params(axis="x", labelrotation=30, labelsize=6); _clean(ax); fig.tight_layout(pad=0.3); fig.savefig(path, dpi=200); plt.close(fig)
def fig_d4(path):
    rows = table("g5_adversarial_auc"); ser = [dict(label=r["feature_set"].replace("minus MI, QS, geo (distance/equip/weight only)", "distance, equipment, weight only").replace("minus market_index & quote_signal", "minus market_index and quote_signal").replace("all features (no date)", "all features, no date"), est=float(r["AUC"])) for r in rows]
    bars(ser, path, "AUC (0.5 = no difference)", fmt="{:.3f}")
def fig_d5(path):
    fig, ax = plt.subplots(figsize=(3.7, 1.42)); rows = table("p3i_dec_lane"); m = [int(r["month"]) for r in rows]
    ax.bar(np.array(m) - 0.2, [int(r["rows"]) for r in rows], 0.4, color=C1, label="all equipment"); ax.bar(np.array(m) + 0.2, [int(r["rows_chart_equipment"]) for r in rows], 0.4, color=C0, label="Dry Van (chart equipment)")
    ax.set_xticks(m); ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct"], fontsize=6.3); ax.set_ylabel("rows on the lane"); ax.legend(frameon=False, fontsize=6.2); _clean(ax); fig.tight_layout(pad=0.3); fig.savefig(path, dpi=200); plt.close(fig)

def dpanel(id_, pagestore, claim, test, figfn, wide, rows, rule, verdict):
    p = PF / f"{id_}.png"; figfn(p)
    from PIL import Image as PI
    w0, h0 = PI.open(p).size
    nums = Table([[Paragraph("series", CELLB), Paragraph("value", CELLB)]] + [[Paragraph(a, CELL), Paragraph(b, CELL)] for a, b in rows], colWidths=[2.0 * inch, 1.5 * inch] if not wide else [3.0 * inch, 3.6 * inch])
    nums.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, 0), .4, colors.grey), ("TOPPADDING", (0, 0), (-1, -1), 1), ("BOTTOMPADDING", (0, 0), (-1, -1), 1), ("LEFTPADDING", (0, 0), (-1, -1), 2)]))
    head = [[Paragraph(f"<b>{id_} · {DNAMES[id_]}</b>: {claim}", CELL), ""], [Paragraph(f"<b>Test (training rows, raw data).</b> {test}", SM), ""]]
    sty = [("SPAN", (0, 0), (1, 0)), ("SPAN", (0, 1), (1, 1)), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e6eef3")), ("BOX", (0, 0), (-1, -1), .6, colors.HexColor("#14405a")), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
    tail = [Paragraph(f"<b>Rule.</b> {rule}", SM), Paragraph(f"<b>Verdict.</b> {verdict}", SM)]
    if wide:
        img = Image(str(p), width=7.1 * inch, height=7.1 * inch * h0 / w0); box = Table(head + [[img, ""], [nums, ""], [tail, ""]], colWidths=[3.6 * inch, 3.65 * inch], style=TableStyle(sty + [("SPAN", (0, 2), (1, 2)), ("SPAN", (0, 3), (1, 3)), ("SPAN", (0, 4), (1, 4))]))
    else:
        iw = 3.55 * inch; ih = min(iw * h0 / w0, 2.0 * inch); img = Image(str(p), width=ih * w0 / h0, height=ih)
        box = Table(head + [[[img, Spacer(1, 2), nums], tail]], colWidths=[3.6 * inch, 3.65 * inch], style=TableStyle(sty))
    return KeepTogether([Anchor(id_, pagestore, (f"{id_} · {DNAMES[id_]}", 1)), box, Spacer(1, 5)])

def d_panels(pg):
    S = []
    S.append(dpanel("D1", pg, f"Rate per mile falls with distance (Dry Van median ${RPM('Dry Van', 'up to 300')} up to 300 miles, ${RPM('Dry Van', 'over 2,000')} over 2,000); Flatbed and Reefer sit about {KVT('p3i_regression', 'flatbed_pct', '.0f')}% and {KVT('p3i_regression', 'reefer_pct', '.0f')}% above Dry Van; the log-log line is nearly straight but bends slightly.",
        f"Median rate per mile by equipment and distance band (all {D('n_train', ',.0f')} rows); OLS of log rate on log distance, equipment and weight, then with squared log distance, on the {KVT('p3i_regression', 'n_rows', ',.0f')} rows with rate per mile at most 4 (label outliers excluded). Right plot: 20 equal-count distance bins, each bin's mean minus the straight-line fit.", fig_d1, True,
        [("Dry Van median rate per mile, up to 300 / over 2,000 miles", f"${RPM('Dry Van', 'up to 300')} / ${RPM('Dry Van', 'over 2,000')} (ratio {KVT('p3i_regression', 'dryvan_rpm_short_over_long', '.2f')})"),
         ("Flatbed / Reefer premium over Dry Van, equal distance and weight", f"{KVT('p3i_regression', 'flatbed_pct', '+.1f')}% / {KVT('p3i_regression', 'reefer_pct', '+.1f')}%"),
         ("rate change per 10,000 lb of weight", f"{KVT('p3i_regression', 'weight_pct_per_10k', '+.1f')}%"),
         ("elasticity of rate to distance (straight line)", KVT("p3i_regression", "elasticity_linear", ".3f")),
         (f"local slope at the 5th / 95th percentile distance ({KVT('p3i_regression', 'dist_p05', ',.0f')} / {KVT('p3i_regression', 'dist_p95', ',.0f')} miles)", f"{KVT('p3i_regression', 'slope_p05', '.3f')} / {KVT('p3i_regression', 'slope_p95', '.3f')}"),
         ("coefficient of squared log distance (HC1 t)", f"{KVT('p3i_regression', 'b_ld2', '.4f')} ({KVT('p3i_regression', 't_ld2', '.1f')})"),
         ("R-squared, straight line / with squared term", f"{KVT('p3i_regression', 'r2_linear', '.4f')} / {KVT('p3i_regression', 'r2_quadratic', '.4f')}")],
        "Descriptive; the squared term is judged by the ablation E11, not by R-squared.", f"The curvature is small: the squared term adds little explained variance, but removing the distance terms from the model costs {EVCI('E11')} MAE, common (E11, full proof). Kept."))
    S.append(dpanel("D2", pg, f"The rate has a weekly cycle of about {X(max(float(r['rate_effect_pct_vs_mon']) for r in table('p3i_weekday')) - min(float(r['rate_effect_pct_vs_mon']) for r in table('p3i_weekday')), '.0f', 'peak minus trough of the weekday rate effect', 'reports/tables/p3i_weekday.csv')} percent (Monday and Sunday lowest, Wednesday and Thursday highest); market_index has a much larger weekly cycle, with the same shape in validation.",
        f"Weekday effect on log rate: OLS with calendar-week fixed effects, squared log distance, equipment and weight, HC1 intervals, {KVT('p3i_regression', 'n_rows', ',.0f')} rows (Monday = 0). market_index: daily mean minus its calendar-week mean, averaged by weekday, complete weeks only ({T('p3i_weekday', 'mi_weeks_train', '.0f', weekday='Mon')} weeks in training, {T('p3i_weekday', 'mi_weeks_val', '.0f', weekday='Mon')} in validation).", fig_d2, True,
        [("Thursday / Wednesday effect on the rate vs Monday [95% CI]", f"{CI('p3i_weekday', 'rate_effect_pct_vs_mon', 'lo', 'hi', '+.2f', weekday='Thu')}% / {CI('p3i_weekday', 'rate_effect_pct_vs_mon', 'lo', 'hi', '+.2f', weekday='Wed')}%"),
         ("Sunday effect on the rate vs Monday [95% CI]", f"{CI('p3i_weekday', 'rate_effect_pct_vs_mon', 'lo', 'hi', '+.2f', weekday='Sun')}%"),
         ("market_index weekday cycle, peak to trough (index points): training / validation", f"{KVT('p3i_mi_summary', 'mi_weekday_peak_to_trough_train', '.3f')} / {KVT('p3i_mi_summary', 'mi_weekday_peak_to_trough_val', '.3f')}"),
         ("the same training cycle as a share of the mean daily market_index", f"{X(100 * float(row('p3i_mi_summary', key='mi_weekday_peak_to_trough_train')['value']) / float(row('p3i_mi_summary', key='train_daily_mean_mean')['value']), '.0f', '100 x training weekday peak-to-trough / mean daily market_index', 'reports/tables/p3i_mi_summary.csv')}%")],
        "Descriptive.", f"Day-of-week stays in the model (E04: it helps at five of six origins and slightly hurts at R2; E10 is its ablation: removing it costs {EVCI('E10')} MAE, common). market_index repeats a weekly shape at a much larger size than the rate's cycle; see D3."))
    S.append(dpanel("D3", pg, f"market_index is almost purely a date signal: {X(100 * float(row('p3i_mi_summary', key='train_between_date_share')['value']), '.1f', '100 x training between-date share of market_index variance', 'reports/tables/p3i_mi_summary.csv')}% of its variance sits between dates in training and {X(100 * float(row('p3i_mi_summary', key='validation_between_date_share')['value']), '.1f', '100 x validation between-date share', 'reports/tables/p3i_mi_summary.csv')}% in validation, and validation dates all sit below the training average.",
        "Share of the variance of market_index (rows with a value) that is the variance of the per-date mean (between-date variance share); daily means of each file.", fig_d3, False,
        [("dates: training / validation", f"{KVT('p3i_mi_summary', 'train_n_dates', '.0f')} / {KVT('p3i_mi_summary', 'validation_n_dates', '.0f')}"),
         ("daily mean, training: lowest / highest", f"{KVT('p3i_mi_summary', 'train_daily_mean_min', '.2f')} / {KVT('p3i_mi_summary', 'train_daily_mean_max', '.2f')}"),
         ("daily mean, validation: lowest / highest", f"{KVT('p3i_mi_summary', 'validation_daily_mean_min', '.2f')} / {KVT('p3i_mi_summary', 'validation_daily_mean_max', '.2f')}"),
         ("mean of daily means: training / validation", f"{KVT('p3i_mi_summary', 'train_daily_mean_mean', '.3f')} / {KVT('p3i_mi_summary', 'validation_daily_mean_mean', '.3f')}"),
         ("validation dates below the training mean", f"{KVT('p3i_mi_summary', 'val_dates_below_train_mean', '.0f')} of {KVT('p3i_mi_summary', 'validation_n_dates', '.0f')}")],
        "Descriptive.", f"Using market_index would mean extrapolating a date curve fitted on January to October into November and December. The slowly varying version made forecasts worse: {EVCI('E01')} MAE, common (E01, full proof). Not used; day-of-week replaces it."))
    S.append(dpanel("D4", pg, f"My classifier separates the validation file from the training file with AUC {T('g5_adversarial_auc', 'AUC', '.3f', feature_set='all features (no date)')}, but the separation sits in market_index and quote_signal: on distance, equipment and weight alone its AUC is {T('g5_adversarial_auc', 'AUC', '.3f', feature_set='minus MI, QS, geo (distance/equip/weight only)')}.",
        "Histogram gradient-boosted classifier trained to tell validation rows from training rows, 5-fold cross-validated AUC with different feature sets (the date itself excluded); AUC of each single numeric feature as a rank statistic (0.5 = same distribution).", fig_d4, False,
        [("my classifier, all features (no date)", T("g5_adversarial_auc", "AUC", ".3f", feature_set="all features (no date)")), ("minus market_index", T("g5_adversarial_auc", "AUC", ".3f", feature_set="minus market_index")),
         ("minus market_index and quote_signal", T("g5_adversarial_auc", "AUC", ".3f", feature_set="minus market_index & quote_signal")),
         ("single feature AUC: market_index / quote_signal", f"{T('p3i_shift_univariate', 'auc_one_feature', '.3f', feature='market_index')} / {T('p3i_shift_univariate', 'auc_one_feature', '.3f', feature='quote_signal')}"),
         ("single feature AUC: distance / weight", f"{T('p3i_shift_univariate', 'auc_one_feature', '.3f', feature='distance')} / {T('p3i_shift_univariate', 'auc_one_feature', '.3f', feature='weight_abs')}"),
         ("mean market_index: training / validation", f"{T('g5_numeric_shift', 'train_mean', '.3f', feature='market_index')} / {T('g5_numeric_shift', 'val_mean', '.3f', feature='market_index')}")],
        "Descriptive; one classifier family, so it shows where this classifier finds the difference, not that no other one exists.", "The load features are not shifted; the two market columns are. Neither is used as a model input (E01 to E05)."))
    lw = float(row("p3f_b2_lane_effects", lane="Lexington->Fort Wayne")["weight_on_own_data"])
    S.append(dpanel("D5", pg, f"The December chart lane (Lexington to Fort Wayne) has {KVT('p3i_dec_lane_summary', 'lane_rows', '.0f')} training rows, {KVT('p3i_dec_lane_summary', 'lane_rows_chart_equipment', '.0f')} of them Dry Van, and only {KVT('p3i_dec_lane_summary', 'month_rows_min', '.0f')} to {KVT('p3i_dec_lane_summary', 'month_rows_max', '.0f')} rows in any month: well covered for a lane, too few to read a monthly level from.",
        f"Count of training rows on the lane by month, from the raw file; compared with the number of rows on each of the {KVT('p3i_dec_lane_summary', 'n_lanes', ',.0f')} training lanes.", fig_d5, False,
        [("training rows on the chart lane (share of the file)", f"{KVT('p3i_dec_lane_summary', 'lane_rows', '.0f')} ({KVT('p3i_dec_lane_summary', 'share_of_train_pct', '.2f')}%)"),
         ("median rows per lane", KVT("p3i_dec_lane_summary", "lane_median_rows", ".0f")), ("lanes with more rows than the chart lane", KVT("p3i_dec_lane_summary", "lanes_larger", ".0f")),
         ("weight of the lane's own rows in its shrunk lane effect", X(lw, ".2f", "weight_on_own_data of Lexington->Fort Wayne", "reports/tables/p3f_b2_lane_effects.csv"))],
        "Descriptive.", f"The chart level is not read from the lane's own few rows: it is the model's training level plus day-of-week (section 7), and the lane's own effect is shrunk toward zero. The uncertainty that matters is the level (E19, E20)."))
    return S

def what_data_shows(pg):
    S = [Anchor("b1", pg, ("B1. Data findings in full", 1)), P("B1. Data findings in full (section 2 summarises them)", H1, ),
         P(f"Key findings from exploring the {D('n_train', ',.0f')} labelled loads and the {D('n_val', ',.0f')} validation loads, each with the modelling decision it led to. Figures are computed from the raw files by scripts/p3i_data_findings.py (panels D1 to D5 in the appendix) or come from the tables named in the panels (E07, E09). Quality problems are in B2.")]
    pr = lambda i: f"page {pg.get(i, '?')}"
    rows = [["#", "finding", "so what (modelling decision)", "proof"],
      ["1", f"<b>Distance and equipment.</b> Rate per mile falls with distance: Dry Van median ${RPM('Dry Van', 'up to 300')} up to 300 miles, ${RPM('Dry Van', 'over 2,000')} over 2,000. Flatbed and Reefer cost {KVT('p3i_regression', 'flatbed_pct', '+.1f')}% and {KVT('p3i_regression', 'reefer_pct', '+.1f')}% more than Dry Van at equal distance and weight; 10,000 lb adds {KVT('p3i_regression', 'weight_pct_per_10k', '+.1f')}%.",
       "Model log rate (prices move in percentages) on log distance, equipment and weight.", f"D1, {pr('D1')}"],
      ["2", f"<b>The distance curve bends.</b> On log-log axes the line is nearly straight (slope {KVT('p3i_regression', 'elasticity_linear', '.2f')}) but steeper at long hauls: local slope {KVT('p3i_regression', 'slope_p05', '.3f')} at {KVT('p3i_regression', 'dist_p05', ',.0f')} miles, {KVT('p3i_regression', 'slope_p95', '.3f')} at {KVT('p3i_regression', 'dist_p95', ',.0f')} miles (squared-term t = {KVT('p3i_regression', 't_ld2', '.1f')}).",
       f"A squared log-distance term and equipment-by-distance terms; small but real: removing them costs {EVCI('E11')} MAE (E11).", f"D1, {pr('D1')}; E11, {pr('E11')}"],
      ["3", f"<b>City and lane.</b> {B2V('n_cities', '.0f')} city effects are small (largest {X(100 * float(B2S['max_abs_raw']), '.1f', '100 x largest raw city effect (log points)', 'reports/tables/p3f_b2_summary.json')}%) and well estimated ({B2V('min_n_ends', ',.0f')} to {B2V('max_n_ends', ',.0f')} loads per city), so shrinking barely moves them (standard deviation of the effects in log units: {B2V('raw_sd')} raw, {B2V('shrunk_sd')} shrunk). Lanes are noisier (median {B2V('median_lane_rows', '.0f')} loads): {B2V('lane_raw_sd')} raw, {B2V('lane_shrunk_sd')} shrunk. Still, removing city and lane effects costs {EVCI('E07')} MAE, the most of any component.",
       "Keep city effects, shrink lane effects hard toward their region, and give an unseen city its region's average.", f"E07, {pr('E07')}; E09, {pr('E09')}"],
      ["4", f"<b>Weekly pattern.</b> Within a calendar week the rate is lowest on Monday and Sunday and highest on Wednesday and Thursday (Thursday is {T('p3i_weekday', 'rate_effect_pct_vs_mon', '+.2f', weekday='Thu')}% above Monday). market_index has a far larger weekly cycle ({KVT('p3i_mi_summary', 'mi_weekday_peak_to_trough_train', '.2f')} index points peak to trough), the same in validation.",
       "Day-of-week dummies go into the model (E04, E10).", f"D2, {pr('D2')}"],
      ["5", f"<b>market_index is a date signal.</b> {X(100 * float(row('p3i_mi_summary', key='train_between_date_share')['value']), '.1f', '100 x training between-date share of market_index variance', 'reports/tables/p3i_mi_summary.csv')}% of its variance sits between dates in training ({KVT('p3i_mi_summary', 'train_n_dates', '.0f')} dates), {X(100 * float(row('p3i_mi_summary', key='validation_between_date_share')['value']), '.1f', '100 x validation between-date share', 'reports/tables/p3i_mi_summary.csv')}% in validation. Validation daily means run {KVT('p3i_mi_summary', 'validation_daily_mean_min', '.2f')} to {KVT('p3i_mi_summary', 'validation_daily_mean_max', '.2f')}, all {KVT('p3i_mi_summary', 'val_dates_below_train_mean', '.0f')} dates below the training average {KVT('p3i_mi_summary', 'train_daily_mean_mean', '.2f')}.",
       f"Not used as a feature: it would extrapolate a January-October date curve, and it made late forecasts worse ({EVCI('E01')} MAE, E01). Day-of-week replaces it.", f"D3, {pr('D3')}; E01, {pr('E01')}"],
      ["6", f"<b>Train versus validation shift.</b> My classifier tells the files apart with AUC {T('g5_adversarial_auc', 'AUC', '.3f', feature_set='all features (no date)')}; without market_index {T('g5_adversarial_auc', 'AUC', '.3f', feature_set='minus market_index')}; on distance, equipment and weight alone {T('g5_adversarial_auc', 'AUC', '.3f', feature_set='minus MI, QS, geo (distance/equip/weight only)')}.",
       "The load features look alike in both files; the shift sits in market_index and quote_signal, which are left out.", f"D4, {pr('D4')}"],
      ["7", f"<b>December chart lane: few rows per month.</b> Its lane has {D('dec_lane_rows_train')} training rows ({KVT('p3i_dec_lane_summary', 'lane_rows_chart_equipment', '.0f')} Dry Van), {KVT('p3i_dec_lane_summary', 'month_rows_min', '.0f')} to {KVT('p3i_dec_lane_summary', 'month_rows_max', '.0f')} per month: more than all but {KVT('p3i_dec_lane_summary', 'lanes_larger', '.0f')} of {KVT('p3i_dec_lane_summary', 'n_lanes', ',.0f')} lanes, yet too few to read a monthly level.",
       "The chart level is the model's training level plus day-of-week, not the lane's own recent rows (section 7).", f"D5, {pr('D5')}"]]
    S += [tbl(rows, [0.2 * inch, 3.65 * inch, 2.4 * inch, 1.0 * inch], size=CELL), Spacer(1, 4)]
    return S

def app_summary(pg, final=None):
    S = []; per_o = [float(row("p3f_headline_paired", model="candidate-v3", ref="B3", scope=k, subset="all", metric="MAE")["diff"]) for k in ("R1", "R2", "R3", "R4", "R5", "R6")]
    S += [Anchor("b8", pg, ("B8. Summary in full", 1)), P("B8. Summary in full (task, headline table, five findings)", H1),
          P(f"<b>Task.</b> Predict <i>posted_rate</i> for {D('n_val', ',.0f')} loads dated {D('val_first')} to {D('val_last')} from {D('n_train', ',.0f')} labelled loads dated {D('train_first')} to {D('train_last')}. "
            f"{D('new_city_share_pct', '.1f')}% of the validation rows ({D('n_val_touching_new', ',.0f')}) touch {D('n_new_cities')} cities that never appear in training, and the validation labels do not exist. "
            f"So the first job was a ruler that matches the task: time-forward, with cities withheld, paired and blocked by week."),
          P(f"<b>Headline.</b> On identical rows, candidate-v3 has MAE ${HS('mix_MAE', 'candidate-v3')} on the 88/12 validation mix against ${HS('mix_MAE', 'B3')} for the Phase 0 baseline B3 "
            f"(difference {HCI('candidate-v3', 'B3', 'mix')} dollars, 95% paired week-block bootstrap). It is better than B3 at each of the six origins (differences from {X(min(per_o), '.2f', 'min over R1-R6 of candidate-v3 minus B3 MAE', 'reports/tables/p3f_headline_paired.csv')} to {X(max(per_o), '.2f', 'max over R1-R6 of candidate-v3 minus B3 MAE', 'reports/tables/p3f_headline_paired.csv')}).")]
    S += [tbl([["MAE ($), lower is better", "validation mix (88/12)", "common R4-R6", "pooled R1-R6", "new-city rows"]] +
              [[m] + [HS(c, m) for c in ("mix_MAE", "common_MAE", "pooled_MAE", "new_MAE")] for m in ("B3", "candidate-final", "candidate-v3")], [1.9 * inch, 1.35 * inch, 1.2 * inch, 1.2 * inch, 1.2 * inch]), Spacer(1, 4)]
    S += [Image(str(PF / "headline.png"), width=6.6 * inch, height=6.6 * inch * 2.0 / 7.2), Spacer(1, 3), P("<b>Five findings that shaped the model</b> (each has a proof panel in Appendix C; the index in Appendix A gives its page):"),
          B(f"<b>The ruler.</b> Same base model (the candidate-final stack, without the later layers), same rows: a random 5-fold split reports MAE ${RV('MAE final_random', 'pooled')} over the six origins, the forward test ${RV('MAE final_forward', 'pooled')} (gap {RVCI('gap, candidate-final: random - forward', 'pooled')}). "
            f"The gap is largest when prices are moving, which is the November-December risk: it sits at the early origins, where the level was still moving (R1-R3 gaps {T('p3f_b1_per_origin', 'gap', '.2f', origin='R3', model='final')} to {T('p3f_b1_per_origin', 'gap', '.2f', origin='R2', model='final')}), and at the three late origins it is {RV('gap, candidate-final: random - forward', 'common', f='+.2f')}, about {X(-100 * float(row('p3f_b1_random_vs_forward', scope='common', contrast='gap, candidate-final: random - forward')['estimate']) / float(row('p3f_b1_random_vs_forward', scope='common', contrast='MAE final_forward')['estimate']), '.1f', '100 x (forward - random) / forward MAE, common R4-R6', 'reports/tables/p3f_b1_random_vs_forward.csv', key='gap_common_pct')}% (E13). Time-based validation is not optional here."),
          B(f"<b>Data traps.</b> {D('n_outliers', ',.0f')} training rows ({D('outlier_share_pct', '.2f')}%) have a rate per mile above 4 and carry {X(100 * float(row('p3f_evidence', id='E06a')['estimate']), '.0f', '100 x pooled share of squared error (E06a)', 'reports/tables/p3f_evidence.csv', key='E06a_pct')}% of the squared error; "
            f"a boosted classifier cannot predict them from the features (AUC {EV('E06b', f='.2f')}). Dropping them is worse; down-weighting them is better ({EV('E06c', f='+.2f')} MAE, common). Weights are negative, capped or missing in a few percent of rows, and the negative and missing ones are about twice as common in the validation set (section 3)."),
          B(f"<b>The model in one picture</b> (section 5): a ridge on log rate, city and lane effects shrunk toward a region, a small gradient-boosted layer on out-of-fold residuals, a post-hoc quarter-end term for December Flatbed/Reefer, and a December level that is persistence plus day-of-week."),
          B(f"<b>Negative findings, with proof.</b> The market index hurts (slow version {EV('E01', f='+.2f')} MAE worse, common), quote_signal showed almost no correlation with the price residual (a correlation check, not a model test: partial proof, E05) and shifts between the files, recency windows tie, and a boosted-tree model alone is {SV('E16', 'GBM alone vs log-linear (T0)', f='+.2f')} MAE worse than the log-linear structure."),
          B(f"<b>The risk.</b> The November-December level. Past two-month persistence errors ranged from {SV('E19', 'R2', f='+.2f')}% to {SV('E19', 'R5', f='+.2f')}% (RMS {EV('E19', f='.2f')}%), which costs about ${X((float(row('p3c_c4_edge_over_b3', scope='common', labels='all rows', level_error_pct=-5)['V3_MAE']) - float(row('p3c_c4_edge_over_b3', scope='common', labels='all rows', level_error_pct=-1)['V3_MAE'])) / 4, '.0f', '(MAE at -5% minus MAE at -1%)/4, candidate-v3, common', 'reports/tables/p3c_c4_edge_over_b3.csv')} of MAE per 1% of level error, "
            f"but candidate-v3 still beats B3 at every imposed shift from -5% to +5% (smallest edge ${EV('E20', f='.2f')}). No labels exist to check the level itself.")]
    return S
def index_block(pg):
    S = [Anchor("appendix", pg, ("Appendix A. Claim → proof index (23 rows)", 0)), Anchor("index", pg), P("Appendix A. Claim → proof index", H1), P("One row per finding: the claim, the headline estimate with its 95% interval where one exists, the verdict, and the appendix page with the proof panel (test design, figure, numbers, rule, verdict). Partial proofs are marked ‘partial’ and say what is missing on the panel.", SM)]
    ix = [["id", "claim", "estimate [95% CI]", "verdict", "proof", "page"]]
    for r in table("p3f_evidence"):
        i = r["id"]; est = "" if r["estimate"] in ("nan", "") else reg(_fmt(float(r["estimate"]), PFMT.get(i, ".2f")), f"p3f_evidence|{i}|estimate|{PFMT.get(i, '.2f')}", "reports/tables/p3f_evidence.csv", i)
        if r["ci_lo"] not in ("nan", "") and r["ci_hi"] not in ("nan", ""): est += f" [{reg(_fmt(float(r['ci_lo']), PFMT.get(i, '.2f')), f'p3f_evidence|{i}|ci_lo|{PFMT.get(i, chr(46)+chr(50)+chr(102))}', 'reports/tables/p3f_evidence.csv', i)}, {reg(_fmt(float(r['ci_hi']), PFMT.get(i, '.2f')), f'p3f_evidence|{i}|ci_hi|{PFMT.get(i, chr(46)+chr(50)+chr(102))}', 'reports/tables/p3f_evidence.csv', i)}]"
        ix.append([i, r["claim"], est, r["verdict"], r["proof_status"], str(pg.get(i, "?"))])
    S += [tbl(ix, [0.36 * inch, 2.75 * inch, 1.15 * inch, 1.95 * inch, 0.42 * inch, 0.36 * inch], size=TINY, style=[("TOPPADDING", (0, 0), (-1, -1), 0.7), ("BOTTOMPADDING", (0, 0), (-1, -1), 0.7)])]
    return S
def app_quality(pg, final=None):
    S = []
    # ---------------- data
    cq = lambda q, col: T("g3_ratio_quantiles", col, ".2f", quantile=q)
    fc = lambda frame, col, f=".0f": T("g2_flag_counts", col, f, frame=frame)
    S += [Anchor("b2", pg, ("B2. Data and its quality issues in full", 1)), P("B2. Data and its quality issues in full (section 3 summarises them)", H1),
          P(f"The development data are {D('n_train', ',.0f')} loads from {D('train_first')} to {D('train_last')} ({D('train_month_rows_min', ',.0f')} to {D('train_month_rows_max', ',.0f')} per month, {D('n_cities_train')} cities, {D('n_lanes_train', ',.0f')} distinct lanes). The validation file has {D('n_val', ',.0f')} loads: {D('val_nov_rows', ',.0f')} dated November and {D('val_dec_rows', ',.0f')} dated December. Issues found, with counts and what was done:")]
    pmin = min(float(r["p"]) for r in table("g2_flag_informativeness") if r["flag"] in ("weight_was_negative", "weight_missing", "market_index_missing")); pmax = max(float(r["p"]) for r in table("g2_flag_informativeness") if r["flag"] in ("weight_was_negative", "weight_missing", "market_index_missing"))
    z = lambda f: row("g5_numeric_shift", feature=f)
    issues = [["#", "issue (counts)", "what was done"],
      ["1", f"<b>Label outliers.</b> {D('n_outliers', ',.0f')} of {D('n_train', ',.0f')} training rows ({D('outlier_share_pct', '.2f')}%) have posted_rate / distance > 4. Their rate is {cq(0.5, 'ratio_outliers')} times a distance-and-equipment baseline at the median ({cq(0.01, 'ratio_outliers')} to {cq(0.99, 'ratio_outliers')} from the 1st to the 99th percentile; other rows reach {cq(0.99, 'ratio_nonoutliers')} at the 99th). "
            f"They are {X(100 * float(row('p3f_evidence', id='E06a')['estimate']), '.0f', '100 x pooled share of squared error (E06a)', 'reports/tables/p3f_evidence.csv', key='E06a_pct')}% of the squared error but {X(100 * float(SER['E06a'][1]['est']), '.0f', '100 x share of absolute error (E06a series)', 'reports/tables/p3f_evidence_series.json', key='E06a_abs_pct')}% of the absolute error, and not predictable from the features by a boosted classifier (AUC {EV('E06b', f='.2f')}).",
       f"Kept, and down-weighted (Huber-style, c = 1.345): {X(100 * float(FI('share of window rows with weight < 0.999')), '.1f', '100 x share of window rows with weight < 0.999', 'reports/tables/p3e_final_fit_info.csv')}% of the shipped window's rows get a weight below 1, mostly ordinary large residuals. Dropping rows is worse (E06c). MAE is the primary metric because RMSE mostly measures which outliers fall in a window."],
      ["2", f"<b>Weight field.</b> Negative in {fc('train_test', 'weight_was_negative')} rows ({fc('train_test', 'weight_was_negative_pct', '.2f')}%), at the 47,500 cap in {fc('train_test', 'weight_at_cap')} ({fc('train_test', 'weight_at_cap_pct', '.2f')}%), missing in {fc('train_test', 'weight_missing')} ({fc('train_test', 'weight_missing_pct', '.2f')}%); market_index missing in {fc('train_test', 'market_index_missing')}.",
       f"Absolute value, three flags, missing weight -> training median. The negative, missing and market-index-missing flags carry no price information (p from {X(pmin, '.2f', 'min p over the three flags', 'reports/tables/g2_flag_informativeness.csv')} to {X(pmax, '.2f', 'max p over the three flags', 'reports/tables/g2_flag_informativeness.csv')}); the cap flag does ({T('g2_cap_flag_conditional_on_weight', 'cap_pct_effect', '+.1f', model='cap flag, no weight control')}% before and {T('g2_cap_flag_conditional_on_weight', 'cap_pct_effect', '+.1f', model='cap flag + weight_abs (linear)')}% after controlling for weight), so it is kept."],
      ["3", f"<b>Validation is dirtier than training.</b> Negative weights {fc('validation', 'weight_was_negative_pct', '.2f')}% vs {fc('train_test', 'weight_was_negative_pct', '.2f')}%; missing weights {fc('validation', 'weight_missing_pct', '.2f')}% vs {fc('train_test', 'weight_missing_pct', '.2f')}%; market_index missing {fc('validation', 'market_index_missing_pct', '.2f')}% vs {fc('train_test', 'market_index_missing_pct', '.2f')}% (all p below 1e-10).",
       "The same cleaning is applied to both; nothing is imputed from labels. The flags are model inputs, so the extra missingness is seen, not hidden."],
      ["4", f"<b>Unseen cities and lanes.</b> {D('n_new_cities')} validation cities ({D('new_cities')}) never appear in training: {D('n_val_touching_new', ',.0f')} rows, {D('new_city_share_pct', '.2f')}%. {D('val_unseen_lane_pct', '.2f')}% of validation rows sit on lanes absent from training, against {X(100 * min(float(r['unseen_lane_share']) for r in table('g1_unseen_lane_and_outlier_share') if r['fold'] in ('A', 'B', 'C', 'R1', 'R2', 'R3', 'R4', 'R5')), '.2f', 'min unseen-lane share over the Phase 0 test folds', 'reports/tables/g1_unseen_lane_and_outlier_share.csv', key='ul_min')}% to {X(100 * max(float(r['unseen_lane_share']) for r in table('g1_unseen_lane_and_outlier_share') if r['fold'] in ('A', 'B', 'C', 'R1', 'R2', 'R3', 'R4', 'R5')), '.2f', 'max unseen-lane share over the Phase 0 test folds', 'reports/tables/g1_unseen_lane_and_outlier_share.csv', key='ul_max')}% in the Phase 0 test folds (time and random).",
       "Region fallback: an unseen city gets the mean effect of its KMeans region; city holdout is part of the evaluation (section 4)."],
      ["5", f"<b>Train / validation shift.</b> An adversarial classifier separates the two files with AUC {T('g5_adversarial_auc', 'AUC', '.3f', feature_set='all features (no date)')}; {T('g5_adversarial_auc', 'AUC', '.3f', feature_set='minus market_index')} without market_index; {T('g5_adversarial_auc', 'AUC', '.3f', feature_set='minus market_index & quote_signal')} without market_index and quote_signal; {T('g5_adversarial_auc', 'AUC', '.3f', feature_set='minus MI, QS, geo (distance/equip/weight only)')} on distance, equipment and weight alone. "
            f"Mean market_index is {T('g5_numeric_shift', 'train_mean', '.3f', feature='market_index')} in training and {T('g5_numeric_shift', 'val_mean', '.3f', feature='market_index')} in validation.", "The physical load features are not shifted; the shift sits in market_index and quote_signal, so neither is used as a feature (E01-E05)."],
      ["6", f"<b>Unreliable coordinates.</b> Allentown lies {T('p4_new_validation_cities', 'km1', '.1f', city='Allentown')} km from New York, which a real position would not (they look fuzzed); the other new cities are {X(min(NEARKM), '.0f', 'min km to nearest known city over the new cities other than Allentown and Laredo', 'reports/tables/p4_new_validation_cities.csv')} to {X(max(NEARKM), '.0f', 'max km to nearest known city over the new cities other than Allentown and Laredo', 'reports/tables/p4_new_validation_cities.csv')} km from their nearest known city, Laredo {T('p4_new_validation_cities', 'km1', '.0f', city='Laredo')} km.", "Coordinates only assign cities to six regions; no nearest-city lookup is used."],
      ["7", f"<b>December chart rows.</b> The {D('n_dec')} rows carry no market_index or quote_signal; their lane has {D('dec_lane_rows_train')} training rows.", "Level = training level plus day-of-week (section 7)."]]
    S += [tbl(issues, [0.2 * inch, 3.9 * inch, 3.15 * inch], size=CELL)]
    return S

# ------------------------------------------------------------------ Phase 3K: standard metrics (F1) and where the model does badly (F2); tables from scripts/p3k_standard_metrics.py (cached predictions)
SMV = lambda scope, metric, col, f: T("p3k_standard_metrics", col, f, scope=scope, metric=metric)
def SMCI(scope, metric, f): return f"{SMV(scope, metric, 'diff', f)} [{SMV(scope, metric, 'lo', f)}, {SMV(scope, metric, 'hi', f)}]"
WB = lambda kind, level, col, f=".2f": T("p3k_where_bad", col, f, kind=kind, level=level)
def WBCI(kind, level, f="+.2f"): return f"{WB(kind, level, 'diff', f)} [{WB(kind, level, 'lo', f)}, {WB(kind, level, 'hi', f)}]"
WBROWS = [(r["kind"], r["level"]) for r in table("p3k_where_bad")]
def standard_metrics_block():
    cols = [("MAE", ".2f", "+.2f"), ("RMSE", ".2f", "+.2f"), ("R2", ".3f", "+.4f"), ("MedAPE", ".2f", "+.2f"), ("MAE_excl", ".2f", "+.2f")]
    rows = [["scope, model", "MAE ($)", "RMSE ($)", "R-squared", "MedAPE (%)", "MAE excl. rate/mile > 4 ($)"]]
    for lab, sc in (("validation mix (88/12)", "mix"), ("common R4-R6", "common"), ("pooled R1-R6", "pooled")):
        rows.append([f"<b>{lab}</b>", "", "", "", "", ""])
        rows.append(["B3"] + [SMV(sc, m, "B3", f) for m, f, _ in cols])
        rows.append(["candidate-v3"] + [SMV(sc, m, "v3", f) for m, f, _ in cols])
        rows.append(["difference [95% CI]"] + [SMCI(sc, m, fd) for m, _, fd in cols])
    sh = lambda col: X(100 * float(row("p3k_outlier_share", model="candidate-v3", scope="common")[col]), ".1f", f"100 x {col} of candidate-v3, common scope (p3k_outlier_share)", "reports/tables/p3k_outlier_share.csv")
    box = tbl(rows, [1.35 * inch, 1.1 * inch, 1.1 * inch, 1.1 * inch, 1.1 * inch, 1.5 * inch], size=CELL, zebra=False,
              style=[("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f0f4f6")) for i in (1, 5, 9)] + [("SPAN", (0, i), (-1, i)) for i in (1, 5, 9)])
    return [P("Standard metrics", H2),
            P(f"Same rows and bootstrap as the table above (difference = candidate-v3 minus B3; the interval is the paired week-block 95% interval; scores from the cached rolling-origin and city-holdout predictions, no model refitted). "
              f"R-squared = 1 - sum of squared errors / sum of squared deviations of the rate from its mean, in dollars on the same rows (for the 88/12 mix, the {CONST('src/split.py', 'VAL_SEEN_SHARE', '.4f')} / {CONST('src/split.py', 'VAL_NEW_SHARE', '.4f')} weighted average of the seen-city and new-city groups, as for every mix score). "
              f"The last column leaves out the label outliers (rate per mile above 4).", SM),
            box,
            P(f"RMSE and R-squared are dominated by the outlier rows: in the common scope the {X(100 * float(row('p3k_outlier_share', model='candidate-v3', scope='common')['share_of_rows']), '.1f', '100 x share_of_rows of candidate-v3, common scope (p3k_outlier_share)', 'reports/tables/p3k_outlier_share.csv')}% of rows with rate per mile above 4 carry {sh('share_of_squared_error')}% of candidate-v3's squared error and {sh('share_of_abs_error')}% of its absolute error. "
              f"So RMSE and R-squared separate the two models only slightly (validation mix R-squared {SMV('mix', 'R2', 'v3', '.3f')} against {SMV('mix', 'R2', 'B3', '.3f')}), while MAE, MedAPE and MAE without the outlier rows all favour candidate-v3 with intervals that exclude 0.", SM), Spacer(1, 3)]
def where_bad_block():
    rows = [["slice", "rows", "mean rate ($)", "B3 MAE ($)", "candidate-v3 MAE ($)", "difference [95% CI]", "v3 MAE, % of mean rate", "MedAPE v3 / B3 (%)"]]; hdr = []
    names = {"equipment": "by equipment", "distance band (miles)": "by distance band (miles)", "month of the test row": "by month of the test row", "city holdout (R4-R6, 10 repeats)": "seen versus new-city rows (city holdout, per repeat)"}
    last = None
    for kind, level in WBROWS:
        if kind != last: hdr.append(len(rows)); rows.append([f"<b>{names[kind]}</b>", "", "", "", "", "", "", ""]); last = kind
        rows.append([level, WB(kind, level, "n", ",.0f"), WB(kind, level, "mean_rate", ",.0f"), WB(kind, level, "B3_MAE"), WB(kind, level, "v3_MAE"), WBCI(kind, level), WB(kind, level, "v3_MAE_pct_mean_rate", ".1f") + "%", f"{WB(kind, level, 'v3_MedAPE')} / {WB(kind, level, 'B3_MedAPE')}"])
    box = tbl(rows, [1.3 * inch, 0.5 * inch, 0.7 * inch, 0.65 * inch, 0.85 * inch, 1.5 * inch, 0.75 * inch, 1.0 * inch], size=CELL, zebra=False,
              style=[("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f0f4f6")) for i in hdr] + [("SPAN", (0, i), (-1, i)) for i in hdr])
    pcts = [float(r["v3_MAE_pct_mean_rate"]) for r in table("p3k_where_bad") if r["kind"] == "distance band (miles)"]; meds = [float(r["v3_MedAPE"]) for r in table("p3k_where_bad") if r["kind"] == "distance band (miles)"]
    diffs = [float(r["diff"]) for r in table("p3k_where_bad")]
    eq = lambda lv: WB("equipment", lv, "v3_MAE"); mo = lambda lv: WB("month of the test row", lv, "v3_MAE")
    f_ = "p3k_where_bad.csv"; gains = lambda kind: [abs(float(r["diff"])) for r in table("p3k_where_bad") if r["kind"] == kind]
    return [P("Where the model does badly", H2),
            P(f"Forward MAE of candidate-v3 and B3 on the identical common-scope rows (R4-R6, scored rows; August and September rows are scored by two origins and counted twice), cut four ways; the seen / new split is the city holdout. "
              f"Candidate-v3 beats B3 in every one of the {X(len(WBROWS), '.0f', 'rows of p3k_where_bad', 'reports/tables/p3k_where_bad.csv')} slices (every interval excludes 0; intervals are not adjusted for the number of slices). Proof panel: E23.", SM),
            box,
            B(f"<b>Equipment.</b> The dollar error is lowest for Flatbed (${eq('Flatbed')}) and similar for Dry Van (${eq('Dry Van')}) and Reefer (${eq('Reefer')}); the gain over B3 is ${X(min(gains('equipment')), '.2f', 'min |diff| over the equipment slices', 'reports/tables/p3k_where_bad.csv')} to ${X(max(gains('equipment')), '.2f', 'max |diff| over the equipment slices', 'reports/tables/p3k_where_bad.csv')} in each."),
            B(f"<b>Distance.</b> Long hauls have the largest dollar errors (${WB('distance band (miles)', 'over 2,000', 'v3_MAE')} over 2,000 miles against ${WB('distance band (miles)', 'up to 300', 'v3_MAE')} up to 300) because dollars scale with distance: relative to the mean rate the error is {X(min(pcts), '.1f', 'min v3_MAE_pct_mean_rate over the distance bands', 'reports/tables/p3k_where_bad.csv')}% to {X(max(pcts), '.1f', 'max v3_MAE_pct_mean_rate over the distance bands', 'reports/tables/p3k_where_bad.csv')}% in every band (MedAPE {X(min(meds), '.2f', 'min v3_MedAPE over the distance bands', 'reports/tables/p3k_where_bad.csv')}% to {X(max(meds), '.2f', 'max v3_MedAPE over the distance bands', 'reports/tables/p3k_where_bad.csv')}%)."),
            B(f"<b>Seen versus new cities.</b> New-city rows have a slightly larger error (${WB('city holdout (R4-R6, 10 repeats)', 'new-city rows', 'v3_MAE')} against ${WB('city holdout (R4-R6, 10 repeats)', 'seen-city rows', 'v3_MAE')} for seen cities) and a smaller gain over B3 (${X(abs(float(row('p3k_where_bad', level='new-city rows')['diff'])), '.2f', '|diff| of the new-city rows', 'reports/tables/p3k_where_bad.csv')} against ${X(abs(float(row('p3k_where_bad', level='seen-city rows')['diff'])), '.2f', '|diff| of the seen-city rows', 'reports/tables/p3k_where_bad.csv')}): the model still works on cities it has not seen."),
            B(f"<b>Month.</b> The error is highest in July (${mo('July')}, {WB('month of the test row', 'July', 'v3_MAE_pct_mean_rate', '.1f')}% of the mean rate) and lowest in August (${mo('August')}); the gain over B3 is ${X(min(gains('month of the test row')), '.2f', 'min |diff| over the month slices', 'reports/tables/p3k_where_bad.csv')} to ${X(max(gains('month of the test row')), '.2f', 'max |diff| over the month slices', 'reports/tables/p3k_where_bad.csv')} in every month. No cause for the July level is tested here."), Spacer(1, 3)]
def where_panel(pagestore):
    """Appendix proof panel E23 (scripts/p3k_standard_metrics.py): forest plot of candidate-v3 minus B3 MAE in each slice; the numbers are in the table of section 6."""
    r = EVR["E23"]; W = table("p3k_where_bad"); p = PF / "E23.png"
    fig, ax = plt.subplots(figsize=(3.4, 1.85)); pos = []; y = 0.0; last = None
    for rr in W:
        if rr["kind"] != last and last is not None: y += 0.7
        pos.append(y); y += 1.0; last = rr["kind"]
    pos = np.array(pos); pos = pos.max() - pos
    for yy, rr in zip(pos, W): ax.plot([float(rr["lo"]), float(rr["hi"])], [yy, yy], color=C0, lw=1.5); ax.plot([float(rr["diff"])], [yy], "o", color=C0, ms=3.2)
    ax.axvline(0, color="#444", lw=.8); ax.set_yticks(pos); ax.set_yticklabels([x["level"].replace("seen-city rows", "seen cities").replace("new-city rows", "new cities") for x in W], fontsize=5.2)
    ax.set_xlabel("MAE difference ($, candidate-v3 - B3)"); _clean(ax); ax.tick_params(axis="y", labelsize=5.2); ax.margins(y=0.03); fig.tight_layout(pad=0.25); fig.savefig(p, dpi=200); plt.close(fig)
    from PIL import Image as PI
    w0, h0 = PI.open(p).size; iw = 3.4 * inch; img = Image(str(p), width=iw, height=iw * h0 / w0)
    gains = [(abs(float(x["diff"])), x["level"]) for x in W]; big = max(gains); small = min(gains)
    est = lambda lv: WBCI(*[(x["kind"], x["level"]) for x in W if x["level"] == lv][0])
    right = [Paragraph(f"<b>Rule.</b> {r['rule']}", SM), Paragraph(f"<b>Verdict.</b> {r['verdict']}.", SM),
             Paragraph(f"<b>Numbers.</b> In dollars the gain over B3 is largest on {big[1]} ({est(big[1])}) and smallest on {small[1]} ({est(small[1])}), as the errors themselves scale with distance; on new-city rows it is {est('new-city rows')}, on seen-city rows {est('seen-city rows')}. MAE, MedAPE and relative error of every slice are in the table of section 6.", SM)]
    head = [[Paragraph(f"<b>E23 · {r['finding']}</b>: {r['claim']}", CELL), ""], [Paragraph(f"<b>Test ({r['scope_origins']}).</b> {r['test_design']}", SM), ""]]
    sty = [("SPAN", (0, 0), (1, 0)), ("SPAN", (0, 1), (1, 1)), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e6eef3")), ("BOX", (0, 0), (-1, -1), .6, colors.HexColor("#14405a")), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
    box = Table(head + [[img, right]], colWidths=[3.6 * inch, 3.65 * inch], style=TableStyle(sty))
    return KeepTogether([Anchor("E23", pagestore, (f"E23 · {r['finding']}", 1)), box, Paragraph(f"<b>Note. </b>{r['caveat']}", TINY), Spacer(1, 5)])

def app_validation(pg, final=None):
    S = []; import re
    m22 = len(table("p3b_family_results")); m4 = len(table("p3c_family_vs_R"))
    reg_m22 = X(m22, ".0f", "rows of p3b_family_results (registered challengers)", "reports/tables/p3b_family_results.csv"); reg_m4 = X(m4, ".0f", "rows of p3c_family_vs_R (registered family)", "reports/tables/p3c_family_vs_R.csv")
    nb = lambda c, s: T("p3f_b1_random_vs_forward", "n_rows", ".0f", scope=s, contrast=c); nwk = lambda c, s: T("p3f_b1_random_vs_forward", "n_weeks", ".0f", scope=s, contrast=c)
    S += [Anchor("b3", pg, ("B3. Validation rules in full", 1)), P("B3. Validation rules in full (4.1 to 4.7; section 4 summarises them)", H1),
          P(f"<b>Principle.</b> The validation file is the future of the training series (the next two months), partly in cities never seen. A split that mixes dates, or never withholds a city, would not measure that. Every choice below follows from this."),
          P(f"<b>4.1 Time-forward rolling origins R1-R6.</b> For each origin the model is fitted on every labelled row before the origin (expanding window, no recency weights) and scored on the next two calendar months (capped at the last labelled day). Nothing after the origin is seen, and every tuning choice is made inside that training window: the shrinkage strengths on an inner split {SPECNUM('61', r'origin - 61 days', 'inner_split_days')} days before the origin, the boosted layer's configuration and number of trees on the window's last two 28-day blocks."),
          Anchor("borigins", pg),
          tbl([["origin", "train on", "train rows", "test window", "test rows"]] + [[k, f"rows before {D(k + '_origin')}", D(k + "_train_rows", ",.0f"), f"{D(k + '_origin')} to {D(k + '_test_end')}", D(k + "_test_rows", ",.0f")] for k in ("R1", "R2", "R3", "R4", "R5", "R6")], [0.5 * inch, 1.7 * inch, 1.0 * inch, 2.2 * inch, 1.0 * inch], size=SM),
          Spacer(1, 2),
          P(f"<b>Scopes.</b> <i>common</i> = R4-R6 (July-September origins; every candidate strategy is feasible there): {T('p3f_b1_random_vs_forward', 'n_rows', ',.0f', scope='common', contrast='MAE final_forward')} test rows in {nwk('MAE final_forward', 'common')} weeks. <i>pooled</i> = R1-R6: {T('p3f_b1_random_vs_forward', 'n_rows', ',.0f', scope='pooled', contrast='MAE final_forward')} rows in {nwk('MAE final_forward', 'pooled')} weeks. Test windows of neighbouring origins overlap, so the same loads are scored more than once; this is why the bootstrap resamples whole weeks."),
          P(f"<b>4.2 City holdout and the 88/12 validation-mix score.</b> At each of R4-R6, {CONST('src/split.py', 'N_HOLDOUT_REPEATS')} repeats withhold {CONST('src/split.py', 'N_NEW_CITIES')} randomly chosen cities (drawn from a generator seeded by the origin month and the repeat, identical for every model): the model is trained without any row touching them and scored on the next two months' rows that do. "
            f"The validation-mix score weights the seen-city rows by {CONST('src/split.py', 'VAL_SEEN_SHARE', '.4f')} and the new-city rows by {CONST('src/split.py', 'VAL_NEW_SHARE', '.4f')}, the composition of the validation file (rows touching one of the {D('n_new_cities')} unseen cities: {D('new_city_share_pct', '.2f')}%). It is the primary score."),
          P(f"<b>4.3 Metric policy.</b> Primary: MAE in dollars (robust to the label outliers, which carry most of the squared error: E06a). Guards: MedAPE and RMSE. Base adoption rule (A22): MAE and MedAPE must improve, and RMSE must not be significantly worse (the pre-registered phases add Holm-adjusted p-values and a margin). The hidden evaluation metric is unknown, so no candidate was allowed to buy MAE with a worse MedAPE or a significantly worse RMSE."),
          P(f"<b>4.4 Paired week-block bootstrap.</b> For two models on identical rows the same resampled weeks are used for both; the statistic is the difference of the metric; {CONST('src/stats.py', 'N_BOOT')} resamples, seed {CONST('src/stats.py', 'SEED')}, 95% percentile intervals (a Bonferroni-level interval for the Phase 3C family of {reg_m4}). Not simulated: the bootstrap's own coverage (E14)."),
          P(f"<b>4.5 Adoption rules and multiplicity control.</b> Phases 1-2C (exploration): adoption rules were written down before the experiments (assumption log), but the experiments were <i>not</i> pre-registered and many comparisons were made without a family-wise correction. Phase 3B: <b>pre-registered</b> before any run (commit 1d9f058): one family of {reg_m22} challengers, Holm-adjusted bootstrap p-values and adoption conditions fixed in advance. "
            f"Phase 3C: <b>pre-registered</b> (commit 4105d69): a family of {reg_m4} combinations against the Phase 3B result, Holm-adjusted p-values, a margin of 1.0 MAE on the validation mix and level/weekday/band gates. The quarter-end term, day-of-week and city-effect choices come from the exploratory phases and are labelled as such (E04, E07, E18)."),
          P("<b>4.6 What was fixed before test scoring, and what was not.</b> Fixed in code before the final fit: origins, city plans and seeds (src/split.py), metrics, the bootstrap, the adoption rules, the data cleaning (no fitted statistics), and the nested time-CV used for every hyper-parameter. <b>Not untouched:</b> the model structure was chosen in Phases 1-2C while looking at the same six origins, so R1-R6 are development evidence, not a held-out test; the validation labels do not exist, so no number in this report is a test-set score."),
          Anchor("brandom", pg), P("<b>4.7 Demonstration: what a random split would have said.</b> Same candidate-final stack, same features, same rows; only the protocol differs. Random 5-fold CV over all 48,000 rows (each row predicted by a model trained on the other four folds, before and after it, same week included) against the cached forward predictions, scored on the identical rows with the paired bootstrap:"),
          Image(str(FIG / "p3f_b1_random_vs_forward.png"), width=6.55 * inch, height=6.55 * inch * 3.7 / 9.6),
          P(f"Over R1-R6 the random split reports MAE ${RV('MAE final_random', 'pooled')} against ${RV('MAE final_forward', 'pooled')} forward: it flatters the model by {RVCI('gap, candidate-final: random - forward', 'pooled')} dollars, and it also overstates the gain over B3 (random {RV('gain of candidate-final over B3 under random CV (final - B3)', 'pooled')} vs forward {RV('gain of candidate-final over B3 under forward evaluation (final - B3)', 'pooled')}; difference {RVCI('random CV vs forward gain (random gain - forward gain; positive = random shows a smaller gain)', 'pooled')}). "
            f"The gap is concentrated at the early origins, where the level was still moving (R1-R3 gaps {T('p3f_b1_per_origin', 'gap', '.2f', origin='R3', model='final')} to {T('p3f_b1_per_origin', 'gap', '.2f', origin='R2', model='final')}); on R4-R6 it is {RVCI('gap, candidate-final: random - forward', 'common')}, about {X(-100 * float(row('p3f_b1_random_vs_forward', scope='common', contrast='gap, candidate-final: random - forward')['estimate']) / float(row('p3f_b1_random_vs_forward', scope='common', contrast='MAE final_forward')['estimate']), '.1f', '100 x (forward - random) / forward MAE, common R4-R6', 'reports/tables/p3f_b1_random_vs_forward.csv', key='gap_common_pct')}% of the forward MAE. The gap is largest when prices are moving, which is the November-December risk (that it follows the level movement is read off six origins, not isolated by a separate test). A random split also never withholds a city: for new cities, training on all other dates instead of only earlier ones changes the new-city MAE by only {T('p3f_b1b_city_holdout', 'estimate', '+.2f', contrast='gap, candidate-final, new cities: random - forward')} [{T('p3f_b1b_city_holdout', 'lo', '+.2f', contrast='gap, candidate-final, new cities: random - forward')}, {T('p3f_b1b_city_holdout', 'hi', '+.2f', contrast='gap, candidate-final, new cities: random - forward')}] (same cities, same rows), so the city holdout is needed for a different reason: it measures the {D('new_city_share_pct', '.0f')}% of the validation file that a random split cannot represent.")]
    return S
def app_model(pg, final=None):
    S = []
    S += [Anchor("b4", pg, ("B4. The model and what each part is worth, in full", 1)), P("B4. The model and what each part is worth, in full (section 5 shows the figure)", H1),
          P("Plain-words reading: the base prediction is a log-linear price per load from distance, equipment, weight and weekday. A city (and lane) is a little more or less expensive than that; the effect is estimated from the city's own rows and shrunk toward its region, so a city with few rows, or a new one, borrows from its neighbours. A boosted-tree layer then learns what is left, but only from <i>out-of-fold</i> residuals (each row's own label never enters its own input), so a row's label does not reach its own correction. Outlier rows are down-weighted everywhere they would pull. December Flatbed/Reefer loads carry a half-strength quarter-end premium; the December level is the training level plus the weekly cycle.", BODY),
          P("<b>Measured contribution of each component</b> (MAE in dollars; paired week-block bootstrap, 95% CI; 'removing it costs' = MAE rises without it; negative differences = better). Components are not additive and were measured at different phases against different references.", BODY)]
    comp = [["component", "measured contribution", "scope", "panel"],
      ["Everything in candidate-final vs the Phase 0 baseline B3", CI("p2c_headline_paired", "diff", "lo", "hi", "+.2f", model="FINAL (frozen)", ref="B3 (Phase 0)", scope="mix", subset="all", metric="MAE"), "mix", "E15"],
      ["Shrunk city + lane effects, region fallback", f"removing it costs {SC('E07', 'common')}", "common", "E07"],
      ["of which the lane part", f"removing it costs {SC('E09', 'common')}", "common", "E09"],
      ["Distance terms", f"removing it costs {SC('E11', 'common')}", "common", "E11"],
      ["Day-of-week effect", f"removing it costs {SC('E10', 'common')}; at R2 it slightly hurts (not significant)", "common", "E04, E10"],
      ["Bag of 20 region partitions", f"removing it costs {SC('E11b', 'MAE gain of the bag (common)')}; an order fix (spread across city orderings ${T('p2c_e6a_prediction_spread', 'mean_pairwise_abs_change_usd', '.2f', n_init=10, group='ALL 12,000 rows')} to ${T('p2c_e6_spread_comparison', 'mean_pairwise_abs_change_usd', '.2f', model='P2C_F2a (5 independent bags)')} per row)", "common", "E11b"],
      ["Huber-style outlier down-weights (C3b)", f"vs candidate-final: {CI('p3c_family_vs_final', 'mix_MAE_diff', 'mix_MAE_lo', 'mix_MAE_hi', '+.2f', id='R')} mix; {CI('p3c_family_vs_final', 'common_MAE_diff', 'common_MAE_lo', 'common_MAE_hi', '+.2f', id='R')} common", "mix, common", "E06c, E17"],
      ["Huber LightGBM on out-of-fold residuals (K5)", f"vs C3b alone: {CI('p3c_family_vs_R', 'mix_MAE_diff', 'mix_MAE_lo', 'mix_MAE_hi', '+.2f', id='K5')} mix; {CI('p3c_family_vs_R', 'common_MAE_diff', 'common_MAE_lo', 'common_MAE_hi', '+.2f', id='K5')} common; under one alternative reading {SV('E21', 'rcentre_unweighted', f='+.2f')}", "mix, common", "E16, E21"],
      ["Quarter-end term (lambda = 0.5; December Flatbed/Reefer)", f"leave-one-quarter-end-out: {CI('p2a_e2c_loo_paired', 'diff', 'lo', 'hi', '+.2f', held_out='pooled(Mar+Jun+Sep)', lam='0.50', metric='MAE')}; post-hoc (E18)", "Mar/Jun/Sep held out", "E18"],
      ["December level: persistence + day-of-week", f"cannot be scored on labels; the six past level errors have RMS {EV('E19', f='.2f')}%", "R1-R6", "E19, E20"]]
    S += [tbl(comp, [2.2 * inch, 3.6 * inch, 0.8 * inch, 0.65 * inch], size=CELL),
          P(f"Validation-mix MAE of the chain: candidate-final {HS('mix_MAE', 'candidate-final')}, + C3b {T('p3c_family_vs_final', 'mix_MAE', '.2f', id='R')}, + K5 {HS('mix_MAE', 'candidate-v3')} (common scope: {HS('common_MAE', 'candidate-final')}, {T('p3c_family_vs_final', 'common_MAE', '.2f', id='R')}, {HS('common_MAE', 'candidate-v3')}).", SM)]
    return S
def app_results(pg, final=None):
    S = []
    S += [Anchor("b5", pg, ("B5. Results with confidence intervals, per origin", 1)), P("B5. Results with confidence intervals, per origin (section 6 shows the figure)", H1),
          P("candidate-v3 (shipped) against the Phase 0 baseline B3 on identical rows; MAE in dollars; difference = candidate-v3 minus B3 with its 95% paired week-block interval; MedAPE in percent.", BODY)]
    res = [["scope", "candidate-v3 MAE", "B3 MAE", "difference [95% CI]", "MedAPE v3 / B3 (%)"]]
    for lab, sc in (("validation mix (88/12)", "mix"), ("seen-city rows", "seen"), ("new-city rows", "new"), ("common R4-R6", "common"), ("pooled R1-R6", "pooled"), ("R1 (origin Apr)", "R1"), ("R2 (May)", "R2"), ("R3 (Jun)", "R3"), ("R4 (Jul)", "R4"), ("R5 (Aug)", "R5"), ("R6 (Sep)", "R6")):
        res.append([lab, HP("A", ".2f", model="candidate-v3", ref="B3", scope=sc), HP("B", ".2f", model="candidate-v3", ref="B3", scope=sc), HCI("candidate-v3", "B3", sc), f"{T('p3f_headline_scores', sc + '_MedAPE', '.2f', model='candidate-v3')} / {T('p3f_headline_scores', sc + '_MedAPE', '.2f', model='B3')}"])
    S += [tbl(res, [1.7 * inch, 1.2 * inch, 1.0 * inch, 2.2 * inch, 1.2 * inch], size=CELL),
          P(f"The error at R1-R3 is much larger for every model; the level was still rising there (past level errors in section 8), which is the likely reason, though no separate test isolates it. Differences are computed from the unrounded cells, so they can differ by 0.01 from the difference of the printed scores. Quarter-end term excluded from these scores (it touches December only).", SM)]
    S += [CondPageBreak(3.4 * inch), Anchor("b6", pg, ("B6. Standard metrics", 1)), P("B6. Standard metrics", H1)] + standard_metrics_block()[1:] + [CondPageBreak(3.4 * inch), Anchor("b7", pg, ("B7. Where the model does badly", 1)), P("B7. Where the model does badly", H1)] + where_bad_block()[1:]
    return S
def app_december(pg, final=None):
    S = []
    dec = dec_series(); dmin, dmax = min(dec), max(dec)
    lb = jload("p3c_v3_level_band.json"); rms = float(lb["rms_pct"])
    S += [Anchor("b9", pg, ("B9. The December chart: method, level assumption and band", 1)), P("B9. The December chart: method, level assumption and band (section 7 shows the chart)", H1),
          P(f"<b>The exact chart written by the provided score.py</b> (file candidate_december.png, from outputs/candidate_v3/december_chart_inputs.csv: {D('n_dec')} Dry Van loads, Lexington to Fort Wayne, fixed distance and weight, {D('dec_first')} to {D('dec_last')}). Predicted rates run from ${X(dmin, '.2f', 'min of predicted_rate in outputs/candidate_v3/december_chart_inputs.csv', 'outputs/candidate_v3/december_chart_inputs.csv')} to ${X(dmax, '.2f', 'max of predicted_rate in outputs/candidate_v3/december_chart_inputs.csv', 'outputs/candidate_v3/december_chart_inputs.csv')}, a weekly cycle of about ${X(dmax - dmin, '.0f', 'max minus min of December predictions', 'outputs/candidate_v3/december_chart_inputs.csv')} peak to trough.", BODY),
          P(f"<b>How it is produced.</b> The shipped model is fitted once on all {D('n_train', ',.0f')} labelled rows with origin {D('train_last')} + 1 day and predicts the {D('n_dec')} chart rows with the same code path as the validation rows (the chart rows' coordinates are taken from the training rows of their two cities; they have no market_index or quote_signal).", BODY),
          P(f"<b>Level assumption.</b> Persistence: the December level is the training level at the end of October, with the day-of-week effects and no holiday effect (holiday effects cannot be learned from January-October data). The quarter-end term never touches this chart (Dry Van). <b>Band.</b> The main uncertainty is the level rather than the row-level noise: over the six rolling origins the 2-month persistence level error of the shipped model had RMS {EV('E19', f='.2f')}% (R1-R6 errors {SV('E19', 'R1', f='+.1f')}, {SV('E19', 'R2', f='+.1f')}, {SV('E19', 'R3', f='+.1f')}, {SV('E19', 'R4', f='+.1f')}, {SV('E19', 'R5', f='+.1f')}, {SV('E19', 'R6', f='+.1f')} percent). "
            f"A band of one and two times that RMS around the line (about ${X(rms / 100 * float(np.mean(dec)), '.0f', 'RMS level error x mean December prediction', 'reports/tables/p3c_v3_level_band.json; outputs/candidate_v3/december_chart_inputs.csv')} and ${X(2 * rms / 100 * float(np.mean(dec)), '.0f', '2 x RMS level error x mean December prediction', 'reports/tables/p3c_v3_level_band.json; outputs/candidate_v3/december_chart_inputs.csv')}) is drawn in the repository file reports/figures/december_with_band_v3.png. It is a historical 2-month persistence error, not a forecast interval, and nothing validates the actual November-December level because those labels do not exist.", BODY)]
    return S
def app_risks(pg, final=None):
    S = []
    ur = float(row("p3b_a6_validation_rows_affected", lam="0.5", equipment="both")["rows_affected"]); urp = float(row("p3b_a6_validation_rows_affected", lam="0.5", equipment="both")["share_of_all_validation_rows_pct"])
    S += [Anchor("b10", pg, ("B10. Risks and limitations in full", 1)), P("B10. Risks and limitations in full (section 8 lists them)", H1),
          B(f"<b>The November-December level is the largest risk and is unvalidated.</b> No labels exist after {D('train_last')}. Past 2-month persistence errors were {SV('E19', 'R2', f='+.2f')}% to {SV('E19', 'R5', f='+.2f')}% and the last three origins were within about {X(max(abs(float(x['est'])) for x in SER['E19'][3:]), '.1f', 'max |level error| over R4-R6', 'reports/tables/p3f_evidence_series.json')}%; if the level moves by a few percent the MAE moves by about ${X((float(row('p3c_c4_edge_over_b3', scope='common', labels='all rows', level_error_pct=-5)['V3_MAE']) - float(row('p3c_c4_edge_over_b3', scope='common', labels='all rows', level_error_pct=-1)['V3_MAE'])) / 4, '.0f', '(MAE at -5% minus MAE at -1%)/4, candidate-v3, common', 'reports/tables/p3c_c4_edge_over_b3.csv')} per percent (E20). The model still beats B3 at every imposed shift tested; the policy multiplier is 1.0 (the MAE-optimal one is {T('p3c_c4_optimal_multiplier', 's_opt', '.4f', scope='common', model='V3', labels='all rows')}, a gain of {T('p3c_c4_optimal_multiplier', 'gain_vs_1', '.2f', scope='common', model='V3', labels='all rows')} MAE, not used)."),
          B(f"<b>New cities.</b> {D('n_new_cities')} validation cities ({D('new_city_share_pct', '.1f')}% of rows) are priced from their region's mean effect. In the forward holdout the new-city MAE (${HS('new_MAE', 'candidate-v3')}) is close to the seen-city MAE (${HS('seen_MAE', 'candidate-v3')}); the withheld holdout cities have a nearest known city a median of {X(float(np.median([float(r['km']) for r in table('p4_proximity_pairs')])), '.0f', 'median km to the nearest known city over the holdout pairs', 'reports/tables/p4_proximity_pairs.csv')} km away, the real new cities {X(min(NEARKM), '.0f', 'min km to nearest known city over the new cities other than Allentown and Laredo', 'reports/tables/p4_new_validation_cities.csv')} to {X(max(NEARKM), '.0f', 'max km to nearest known city over the new cities other than Allentown and Laredo', 'reports/tables/p4_new_validation_cities.csv')} km (Laredo {T('p4_new_validation_cities', 'km1', '.0f', city='Laredo')} km). The new-city holdout was not re-run in the blind rebuild."),
          B("<b>The hidden metric is unknown.</b> MAE is optimised and MedAPE / RMSE are guarded. RMSE is dominated by the outlier rows (E06a) and differs little between models."),
          B(f"<b>The quarter-end term is post-hoc.</b> The Mar/Jun/Sep triple was identified after looking at the data: p = {T('p3b_a6_selection_adjusted_p', 'p', '.4f', reading='observed (triple fixed in advance): rank 1 of 120')} unadjusted (rank 1 of 120), {T('p3b_a6_selection_adjusted_p', 'p', '.3f', reading='selected among the 4 equal-3-month-spacing triples: 4/120')} or {T('p3b_a6_selection_adjusted_p', 'p', '.3f', reading='selected among the 20 equally spaced triples: 20/120')} adjusted for selection. It raises {X(ur, ',.0f', 'rows affected at lambda 0.5 (both equipment)', 'reports/tables/p3b_a6_validation_rows_affected.csv')} validation rows ({X(urp, '.1f', 'share of validation rows affected at lambda 0.5', 'reports/tables/p3b_a6_validation_rows_affected.csv')}%, December Flatbed/Reefer) by about {T('p3b_a6_validation_rows_affected', 'mean_change_pct', '.2f', lam='0.5', equipment='both')}% on average, at half strength because of that weak evidence (E18)."),
          B(f"<b>K5's gain depends on one unstated design choice.</b> K5 minus C3b is {SV('E21', 'shipped', f='+.2f')} MAE (validation mix) with the weighted residual centring the code uses; with unweighted centring it is {SV('E21', 'rcentre_unweighted', f='+.2f')}, a gain below the pre-registered margin of 1.0 (E21). The shipped reading is the one documented in docs/model_spec.md."),
          B("<b>Selection effects.</b> All six origins were used while choosing structure (4.6); many challengers were screened; a winner's-curse check exists (Phase 3C) but R1-R6 is development evidence, not a test. Several results are post-hoc combinations (day-of-week, quarter-end)."),
          B(f"<b>What was and was not checked by the blind rebuild.</b> The model was rebuilt blind from the written specification in a separate folder and checked with leakage canaries and deliberately injected bugs ({AUD(('counts', 'mutations_detected'))} of {AUD(('counts', 'mutations_tested'))} detected): candidate-final and C3b were reproduced exactly; K5 was reproduced within tolerance, not exactly (max difference ${AUD(('layer_exactness', 'K5_vs_outputs_candidate_v3_max_abs_usd'), '.2f')}, mean ${AUD(('prediction_diff_vs_candidate_v3', 'mean_abs_usd'), '.2f')} per row). The bootstrap / Holm adjudication, the new-city holdout, the R1-R3 check and the scale sweep were <b>not</b> re-run in the blind rebuild (E22)."),
          ]
    return S
def app_repro(pg, final=None):
    S = [Anchor("b11", pg, ("B11. Reproduction and code map in full", 1)), P("B11. Reproduction and code map in full (section 9 gives the commands)", H1),
          P(f"Repository (tag v1.0): code, pinned requirements, tests, tables, this report's generator. Tested stack: Python 3.14 with the versions in requirements.txt (byte-identical outputs). For another Python (3.9 or newer) the repository has requirements-compat.txt (version ranges): on Python 3.9, 3.10 and 3.11, with the newest and the oldest allowed versions, on the same machine, the validation predictions and December rows were identical to the recorded files (maximum difference ${X(max(max(float(r['val_max_abs_diff']), float(r['dec_max_abs_diff'])) for r in table('p3k_environment_check')), '.2f', 'max abs difference of the validation and December predictions over the environments of p3k_environment_check', 'reports/tables/p3k_environment_check.csv')}); other platforms were not tested.", BODY),
          P("<b>Code map.</b> scripts/predict.sh runs src/p3c_final_v3.py (the shipped model: V3Model, train_and_predict_v3). The city and lane effects and the outlier weights are in src/p3b_models.py (CityShrinkW, HuberWeighted), the boosted residual layer in src/p3c_models.py (GBMSuiteW); cleaning is src/clean.py and the features src/features.py. The evaluation is src/harness.py (rolling origins, city holdout), src/split.py and src/stats.py (paired bootstrap). The figures of section 2 come from scripts/p3i_data_findings.py; score.py validates the output.", BODY),
          Paragraph("python3 -m venv .venv && .venv/bin/pip install -r requirements.txt &nbsp;# (requirements-compat.txt on another Python)<br/>sh scripts/setup_data.sh /path/to/folder/with/the/original/files &nbsp;# copies the four files to data/, checks sha256<br/>sh scripts/predict.sh &nbsp;# candidate-v3: about one minute cold, about 30 s warm; writes outputs/candidate_v3/ and runs score.py<br/>sh scripts/verify_outputs.sh &nbsp;# schema, IDs, no NaN, score.py, sha256 against docs/recorded_hashes.sha256", CODE),
          P(f"Full pipeline from the raw data: <font name='DVM'>sh scripts/run_all.sh</font>, {X(float(row('p3e_c4_fresh_clone', entry='scripts/run_all.sh (all phases, from the raw data)')['wall_seconds']) / 3600, '.1f', 'wall_seconds / 3600 of run_all.sh in p3e_c4_fresh_clone', 'reports/tables/p3e_c4_fresh_clone.csv')} hours measured in a fresh clone. Outputs are deterministic (seed 42, single thread, canonical row order) and were byte-identical across {X(sum(r['all_identical_to_first'] == 'True' for r in table('p3c_c1_reproducibility')), '.0f', 'rows of p3c_c1_reproducibility with all_identical_to_first = True', 'reports/tables/p3c_c1_reproducibility.csv')} recorded comparisons (the committed outputs, three same-environment runs, a fresh clone with a fresh virtualenv). sha256 of the shipped predictions: <font name='DVM'>{SHA('candidate_v3/validation_predictions.csv')}</font>", BODY)]
    return S


# ------------------------------------------------------------------ Phase 3L: figure-led main body (6 pages) -----------------------------------------------------------
# Layout and readability only: no model, prediction or number changes. Every number printed in these pages is read from the repository's tables through the registering helpers
# (text: T/X/D/EV...; numbers drawn inside figures: FN/FT below, recorded in reports/tables/p3l_figure_numbers.csv and checked by audit_fig).
# Palette: slots 1-3 of the dataviz skill's reference palette (blue, orange, aqua), validated with its validate_palette.js (light mode, all-pairs: PASS; the aqua contrast WARN is covered by
# direct labels on every aqua mark). Meaning is fixed across the report: blue = candidate-v3 / the model, orange = baseline B3 or the cost side, aqua = candidate-final, grey = reference.
BLUE, ORANGE, AQUA, GREY, INK, MUTE = "#2a78d6", "#eb6834", "#1baf7a", "#9a9a95", "#1d1d1b", "#555550"
FW = 7.0                                    # figure width in inches = printed width, so font sizes in the figures are true point sizes
TW = 7.2 * inch                             # text width
FUSED = {}                                  # text printed inside figures -> source
def FN(v, f, src, exact=False): s = _fmt(v, f, exact=exact); FUSED.setdefault(s, src); return s
def FT(tab, col, f=".2f", **w): return FN(cell(tab, col, **w), f, f"reports/tables/{tab}.csv {json.dumps(w, sort_keys=True)} [{col}]", exact=tab in EXACT_TABLES)
def FL(label, tab="p3i_rpm_equip_band", col="band_miles"):
    """A label that is itself a table value (a band name): checked against the table, its digits allowed inside figures."""
    assert any(r[col] == label for r in table(tab)), label
    for tok in re.findall(r"\d[\d,]*\.?\d*", label): FUSED.setdefault(tok, f"reports/tables/{tab}.csv [{col}]")
    return label
def FSER(id_, label, col="est", f=".2f"): s = [x for x in SER[id_] if x["label"] == label][0]; return FN(float(s[col]), f, f"reports/tables/p3f_evidence_series.json {id_}/{label} [{col}]")
def FCI(id_, label, f="+.2f"): return f"{FSER(id_, label, 'est', f)} [{FSER(id_, label, 'lo', f)}, {FSER(id_, label, 'hi', f)}]"
def fclean(ax, grid=None):
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=9, length=3); ax.xaxis.label.set_size(9.5); ax.yaxis.label.set_size(9.5)
    if grid: ax.grid(axis=grid, color="#e4e4e0", lw=0.6); ax.set_axisbelow(True)
def audit_fig(fig, name):
    """Every digit-bearing text inside a figure (apart from axis tick labels) must be a number that was formatted from a table (FN/FT) or an id such as R4."""
    fig.canvas.draw(); ticks = {id(t) for ax in fig.axes for axis in (ax.xaxis, ax.yaxis) for tk in axis.get_major_ticks() + axis.get_minor_ticks() for t in (tk.label1, tk.label2)}; ok = {s.lstrip("+-$").rstrip("%") for s in FUSED} | {k[0].lstrip("+-$").rstrip("%") for k in USED}; bad = []
    for t in fig.findobj(matplotlib.text.Text):
        if id(t) in ticks or not t.get_text().strip(): continue
        for tok in re.findall(r"\d[\d,]*\.?\d*", re.sub(r"\b[A-Z]\d+[a-z]?\b|-v\d\b|Phase 0", "", t.get_text())):
            if tok.rstrip(".,") not in ok: bad.append((name, t.get_text(), tok))
    assert not bad, f"hand-typed numbers inside figure {name}: {bad[:4]}"
def fsave(fig, path, name, audit=True):
    fig.savefig(path, dpi=200)
    if audit: audit_fig(fig, name)
    plt.close(fig)
def vlabel(ax, x, y, text, **kw): ax.text(x, y, text, fontsize=9, color=INK, **kw)
def swatch(ax, x, y, color, text, dx=0.022):
    ax.text(x, y, "■", color=color, fontsize=10, transform=ax.transAxes, va="center"); ax.annotate(text, (x, y), xytext=(13, 0), textcoords="offset points", xycoords="axes fraction", color=INK, fontsize=9, va="center")
def ci_bars(ax, ys, est, lo, hi, colors, hatch=None, h=0.55):
    for k, (y, e, l, u, c) in enumerate(zip(ys, est, lo, hi, colors)):
        ax.barh(y, e, height=h, color=c, hatch=(hatch[k] if hatch else None), edgecolor="white" if not (hatch and hatch[k]) else ORANGE, lw=0.6, zorder=2)
        if l != u: ax.plot([l, u], [y, y], color=INK, lw=1.2, zorder=3); ax.plot([l, l], [y - .13, y + .13], color=INK, lw=1.2, zorder=3); ax.plot([u, u], [y - .13, y + .13], color=INK, lw=1.2, zorder=3)
    ax.axvline(0, color=INK, lw=0.8, zorder=1)

def fig_p1(path):
    fig, ax = plt.subplots(figsize=(FW, 2.3)); xs = np.arange(6); w = 0.28; top = 0
    for j, (m, c) in enumerate((("B3", ORANGE), ("candidate-final", AQUA), ("candidate-v3", BLUE))):
        v = [cell("p3f_headline_scores", f"R{k + 1}_MAE", model=m) for k in range(6)]; top = max(top, max(v)); ax.bar(xs + (j - 1) * w, v, w * 0.93, color=c, zorder=2)
        for x, val in zip(xs + (j - 1) * w, v): ax.text(x, val + 3, FN(val, ".0f", f"p3f_headline_scores R_MAE {m}"), ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(xs); ax.set_xticklabels([f"R{k + 1}\norigin {datetime.date.fromisoformat(DF['R' + str(k + 1) + '_origin']).strftime('%b')}" for k in range(6)]); ax.set_ylabel("forward MAE ($)"); ax.set_ylim(0, top * 1.16); fclean(ax, "y")
    for i, (c, t) in enumerate(((BLUE, "candidate-v3 (shipped)"), (AQUA, "candidate-final"), (ORANGE, "B3, Phase 0 baseline"))): swatch(ax, 0.62, 0.93 - 0.075 * i, c, t)
    fig.tight_layout(pad=0.4); fsave(fig, path, "p1")

def fig_p2a(path):
    fig, ax = plt.subplots(figsize=(FW, 1.6)); rows = {}
    for eq, c in (("Dry Van", BLUE), ("Flatbed", AQUA), ("Reefer", ORANGE)):
        bl = ["up to 300", "300-500", "500-800", "800-1,200", "1,200-2,000", "over 2,000"]
        x = [cell("p3l_rpm_band_distance", "median_distance", equipment=eq, band_miles=b) for b in bl]; y = [cell("p3i_rpm_equip_band", "median_rpm", equipment=eq, band_miles=b) for b in bl]; rows[eq] = (x, y)
        ax.plot(x, y, "o-", color=c, ms=4, lw=1.7, zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks([200, 400, 800, 1600, 3200]); ax.set_xticklabels(["200", "400", "800", "1,600", "3,200"]); ax.set_yticks([1.8, 2.0, 2.4, 2.8]); ax.set_yticklabels(["1.8", "2.0", "2.4", "2.8"]); ax.minorticks_off()
    ax.set_xlabel("median distance of the band (miles, log scale)"); ax.set_ylabel("median rate\nper mile ($, log)"); ax.set_xlim(170, 7500); ax.set_ylim(1.5, 3.1); fclean(ax, "y")
    x, y = rows["Dry Van"]; ax.annotate(f"${FT('p3i_rpm_equip_band', 'median_rpm', '.2f', equipment='Dry Van', band_miles='up to 300')}, {FL('up to 300')} mi", (x[0], y[0]), (-12, -26), textcoords="offset points", fontsize=9, color=INK, ha="left", va="top", arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8))
    ax.annotate(f"${FT('p3i_rpm_equip_band', 'median_rpm', '.2f', equipment='Dry Van', band_miles='over 2,000')}, {FL('over 2,000')} mi", (x[-1], y[-1]), (-4, -10), textcoords="offset points", fontsize=9, color=INK, ha="right", va="top")
    for eq, c, lab, dy in (("Reefer", ORANGE, f"Reefer {FT('p3i_regression', 'value', '+.1f', key='reefer_pct')}%", 4), ("Flatbed", AQUA, f"Flatbed {FT('p3i_regression', 'value', '+.1f', key='flatbed_pct')}%", -1), ("Dry Van", BLUE, "Dry Van", -5)):
        ax.text(rows[eq][0][-1] * 1.2, rows[eq][1][-1] * (1 + dy / 100), lab, color=INK, fontsize=9, va="center", ha="left", fontweight="bold" if eq == "Dry Van" else "normal")
    fig.tight_layout(pad=0.4); fsave(fig, path, "p2a")

def fig_p2b(path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(FW, 1.5), gridspec_kw=dict(width_ratios=[1.15, 1]))
    s = SER["E07"]; ys = [1, 0]; est = [x["est"] for x in s]; lo = [x["lo"] for x in s]; hi = [x["hi"] for x in s]
    ci_bars(a, ys, est, lo, hi, [BLUE, BLUE]); a.set_yticks(ys); a.set_yticklabels(["common\n(R4-R6)", "pooled\n(R1-R6)"]); a.set_xlabel("MAE cost of removing city + lane effects ($)"); a.set_xlim(0, 18); a.set_ylim(-0.7, 1.7); fclean(a, "x")
    for y, x in zip(ys, s): a.text(x["hi"] + 0.4, y, f"{FN(x['est'], '+.2f', 'E07 est')}\n[{FN(x['lo'], '.2f', 'E07 lo')}, {FN(x['hi'], '.2f', 'E07 hi')}]", va="center", fontsize=8.6, color=INK)
    sd = lambda k: 100 * float(B2S[k]); xs = np.array([0, 1, 2.6, 3.6]); v = [sd("raw_sd"), sd("shrunk_sd"), sd("lane_raw_sd"), sd("lane_shrunk_sd")]
    b.bar(xs, v, 0.85, color=[GREY, BLUE, GREY, BLUE], zorder=2)
    for x, val in zip(xs, v): b.text(x, val + 0.08, FN(val, ".2f", "p3f_b2_summary sd x 100"), ha="center", fontsize=9, color=INK)
    b.set_xticks([0.5, 3.1]); b.set_xticklabels(["city effects", "lane effects"]); b.set_ylabel("spread of effects\n(SD, % of rate)"); b.set_ylim(0, max(v) * 1.25); fclean(b, "y")
    b.text(0.0, max(v) * 1.2, "raw", fontsize=9, color=MUTE, ha="center"); b.text(1.0, max(v) * 1.2, "shrunk", fontsize=9, color=MUTE, ha="center")
    fig.tight_layout(pad=0.4); fsave(fig, path, "p2b")

def fig_p2c(path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(FW, 1.5), gridspec_kw=dict(width_ratios=[1.35, 1])); rows = table("p3i_mi_daily")
    for nm, c, lab in (("train", BLUE, "training"), ("validation", ORANGE, "validation")):
        r = [x for x in rows if x["file"] == nm]; a.plot([np.datetime64(x["date"]) for x in r], [float(x["mean_market_index"]) for x in r], "-", lw=1.0, color=c)
    a.axhline(cell("p3i_mi_summary", "value", key="train_daily_mean_mean"), color=GREY, lw=0.8, ls=":"); a.set_ylim(a.get_ylim()[0], a.get_ylim()[1] + 0.32 * (a.get_ylim()[1] - a.get_ylim()[0])); a.set_ylabel("daily mean\nmarket_index"); a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b")); a.xaxis.set_major_locator(matplotlib.dates.MonthLocator(interval=2)); fclean(a, "y")
    swatch(a, 0.04, 0.95, BLUE, "training"); swatch(a, 0.30, 0.95, ORANGE, "validation")
    a.text(0.04, 0.82, f"{FN(100 * cell('p3i_mi_summary', 'value', key='train_between_date_share'), '.1f', 'p3i_mi_summary between-date share x 100')}% of the variance is between dates", transform=a.transAxes, fontsize=9.5, va="center", ha="left", color=INK, fontweight="bold")
    labs = [f"R{k}" for k in range(1, 7)]; ser = {x["label"].replace("slow, ", ""): x for x in SER["E01"]}; names = labs + ["common R4-R6"]; ys = list(range(len(names)))[::-1]
    est = [ser[n if n in labs else "common (R4-R6)"]["est"] for n in names]; lo = [ser[n if n in labs else "common (R4-R6)"]["lo"] for n in names]; hi = [ser[n if n in labs else "common (R4-R6)"]["hi"] for n in names]
    for y, e, l, h_, n in zip(ys, est, lo, hi, names):
        c = ORANGE if e > 0 else GREY; b.plot([l, h_], [y, y], color=INK, lw=1.2, zorder=2); b.plot([e], [y], "o", color=c, ms=6 if n.startswith("common") else 4.5, zorder=3)
    b.axvline(0, color=INK, lw=0.8); b.set_yticks(ys); b.set_yticklabels(names); b.set_xlabel("MAE change, feature added ($)")
    b.text(ser["common (R4-R6)"]["est"], ys[-1] - 0.75, FN(ser["common (R4-R6)"]["est"], "+.2f", "E01 est"), fontsize=9, ha="center", color=INK, va="top"); b.set_ylim(-1.5, 6.6); fclean(b, "x")
    fig.tight_layout(pad=0.4); fsave(fig, path, "p2c")

def fig_p2d(path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(FW, 1.5)); rows = table("p3i_weekday"); dd = [r["weekday"] for r in rows]
    e = np.array([float(r["rate_effect_pct_vs_mon"]) for r in rows]); lo = np.array([float(r["lo"]) for r in rows]); hi = np.array([float(r["hi"]) for r in rows])
    a.errorbar(range(7), e, yerr=[e - lo, hi - e], fmt="o-", color=BLUE, ms=5, lw=1.4, capsize=3, zorder=3); a.axhline(0, color=INK, lw=0.8); a.set_xticks(range(7)); a.set_xticklabels(dd); a.set_ylabel("rate vs Monday (%)")
    a.set_title("the rate", fontsize=9.5, color=INK, loc="left"); a.text(3, hi[3] + 0.12, FN(e[3], "+.2f", "p3i_weekday Thu"), ha="center", fontsize=9, color=INK); a.set_ylim(-0.3, 2.9); fclean(a, "y")
    b.plot(range(7), [float(r["mi_dev_train"]) for r in rows], "o-", ms=4.5, color=BLUE, lw=1.4); b.plot(range(7), [float(r["mi_dev_val"]) for r in rows], "s--", ms=4.5, color=ORANGE, lw=1.4); b.axhline(0, color=INK, lw=0.8)
    b.set_xticks(range(7)); b.set_xticklabels(dd); b.set_ylabel("market_index vs\nits week mean"); b.set_title("market_index", fontsize=9.5, color=INK, loc="left"); swatch(b, 0.04, 0.92, BLUE, "training"); swatch(b, 0.04, 0.80, ORANGE, "validation"); b.set_ylim(-0.115, 0.215); fclean(b, "y")
    fig.tight_layout(pad=0.4); fsave(fig, path, "p2d")

def fig_p3a(path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(FW, 2.0), gridspec_kw=dict(width_ratios=[1, 1.05]))
    e06 = {x["label"]: x["est"] for x in SER["E06a"]}; v = [float(DF["outlier_share_pct"]), 100 * e06["share of absolute error"], 100 * e06["share of squared error"]]; ys = [2, 1, 0]
    a.barh(ys, v, 0.55, color=[GREY, BLUE, BLUE], zorder=2); a.set_yticks(ys); a.set_yticklabels(["share of rows", "share of absolute\nerror", "share of squared\nerror"])
    for y, x, src in zip(ys, v, ("p3f_data_facts outlier_share_pct", "E06a abs", "E06a sq")): a.text(x + 1.5, y, f"{FN(x, '.2f' if x < 1 else '.0f', src)}%", va="center", fontsize=9.5, color=INK, fontweight="bold")
    a.set_xlim(0, 112); a.set_xlabel(f"{D('n_outliers', ',.0f')} outlier loads (rate per mile above 4)"); a.set_title("where the error sits", fontsize=9.5, loc="left", color=INK); fclean(a, "x")
    s = {x["label"]: x for x in SER["E06c"]}; order = ["drop (ratio rule T3)", "keep all rows (reference)", "down-weight (C3b)"]; ys = [2, 1, 0]
    ci_bars(b, ys, [s[k]["est"] for k in order], [s[k]["lo"] for k in order], [s[k]["hi"] for k in order], [ORANGE, GREY, BLUE])
    b.set_yticks(ys); b.set_yticklabels(["drop them", "keep as they are", "down-weight\n(shipped)"]); b.set_xlim(-7, 13.5); b.set_xlabel("MAE change vs keeping all rows ($)"); b.set_title("what to do with them", fontsize=9.5, loc="left", color=INK); fclean(b, "x")
    for y, k in zip(ys, order):
        if k.startswith("keep"): continue
        x = s[k]; b.text((x["hi"] + 0.4) if x["est"] > 0 else 0.5, y, FN(x["est"], "+.2f", "E06c " + k), va="center", ha="left", fontsize=9.5, color=INK, fontweight="bold")
    fig.tight_layout(pad=0.4); fsave(fig, path, "p3a")

def fig_p3b(path):
    fig, ax = plt.subplots(figsize=(FW, 1.8)); cats = [("weight_was_negative_pct", "negative weight"), ("weight_at_cap_pct", "weight at the 47,500 cap"), ("weight_missing_pct", "weight missing")]; xs = np.arange(3); w = 0.34
    for j, (fr, c) in enumerate((("train_test", BLUE), ("validation", ORANGE))):
        v = [cell("g2_flag_counts", col, frame=fr) for col, _ in cats]; ax.bar(xs + (j - .5) * w, v, w * 0.93, color=c, zorder=2)
        for x, val in zip(xs + (j - .5) * w, v): ax.text(x, val + 0.05, FN(val, ".2f", f"g2_flag_counts {fr}", exact=True) + "%", ha="center", fontsize=9.5, color=INK, fontweight="bold")
    ax.set_xticks(xs); ax.set_xticklabels([c[1] for c in cats]); ax.set_ylabel("share of rows (%)"); ax.set_ylim(0, 3.2); fclean(ax, "y"); swatch(ax, 0.02, 0.9, BLUE, "training"); swatch(ax, 0.02, 0.78, ORANGE, "validation")
    fig.tight_layout(pad=0.4); fig.subplots_adjust(left=0.085); fsave(fig, path, "p3b")

def fig_p3c(path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(FW, 1.95), gridspec_kw=dict(width_ratios=[1.7, 1])); rows = sorted(table("p4_new_validation_cities"), key=lambda r: -int(r["val_rows"])); n = len(rows); ys = np.arange(n)[::-1]
    a.barh(ys, [int(r["val_rows"]) for r in rows], 0.62, color=BLUE, zorder=2); a.set_yticks(ys); a.set_yticklabels([r["city"] for r in rows], fontsize=9)
    for y, r in zip(ys, rows): a.text(int(r["val_rows"]) + 3, y, FN(int(r["val_rows"]), ",.0f", "p4_new_validation_cities val_rows"), va="center", fontsize=9, color=INK)
    a.set_xlim(0, 235); a.set_xlabel("validation rows touching the city"); fclean(a, "x"); a.tick_params(axis="y", labelsize=9)
    sh = float(DF["new_city_share_pct"]); b.bar([0], [100 - sh], 0.5, color="#d9d9d4", zorder=2); b.bar([0], [sh], 0.5, bottom=100 - sh, color=BLUE, zorder=2)
    b.text(0, 100 - sh / 2, f"{FN(sh, '.2f', 'p3f_data_facts new_city_share_pct')}%", ha="center", va="center", fontsize=10.5, color="white", fontweight="bold"); b.text(0, 50, "rows with no\nunseen city", ha="center", va="center", fontsize=9, color=INK)
    b.set_xlim(-0.8, 0.8); b.set_xticks([]); b.set_ylim(0, 100); b.set_ylabel("share of rows (%)"); fclean(b); b.spines["bottom"].set_visible(False)
    fig.tight_layout(pad=0.4); fsave(fig, path, "p3c")

def fig_p4_timeline(path):
    fig, ax = plt.subplots(figsize=(FW, 2.7)); d0 = datetime.date(2025, 1, 1); doy = lambda s: (datetime.date.fromisoformat(s) - d0).days; end = doy("2025-12-31") + 1
    last = doy(DF["train_last"]) + 1; rows = [(f"R{k}", DF[f"R{k}_origin"], DF[f"R{k}_test_end"], DF[f"R{k}_train_rows"], DF[f"R{k}_test_rows"]) for k in range(1, 7)]; ys = list(range(len(rows) + 2))[::-1]
    for y, (name, o, e, trn, tst) in zip(ys, rows):
        ax.barh(y, doy(o), left=0, height=0.62, color="#9cc0ec", zorder=2); ax.barh(y, doy(e) + 1 - doy(o), left=doy(o), height=0.62, color=ORANGE, zorder=2)
        ax.text(doy(o) / 2, y, f"train on {FN(float(trn), ',.0f', 'p3f_data_facts R_train_rows')} rows", ha="center", va="center", fontsize=9, color=INK); ax.text(doy(o) + (doy(e) + 1 - doy(o)) / 2, y, f"test {FN(float(tst), ',.0f', 'p3f_data_facts R_test_rows')}", ha="center", va="center", fontsize=9, color=INK)
    yc = ys[-2]; o4 = doy(DF["R4_origin"]); ax.barh(yc, doy(DF["R6_test_end"]) + 1 - o4, left=o4, height=0.62, color="white", edgecolor=ORANGE, hatch="////", lw=1.0, zorder=2)
    ax.text(o4 + (doy(DF["R6_test_end"]) + 1 - o4) / 2, yc, f"{CONST('src/split.py', 'N_NEW_CITIES')} cities withheld, {CONST('src/split.py', 'N_HOLDOUT_REPEATS')} repeats", ha="center", va="center", fontsize=9, color=INK, bbox=dict(fc="white", ec="none", pad=1.2))
    yv = ys[-1]; ax.barh(yv, last, left=0, height=0.62, color="#9cc0ec", zorder=2); ax.barh(yv, end - last, left=last, height=0.62, color="white", edgecolor=BLUE, hatch="////", lw=1.0, zorder=2)
    ax.text(last / 2, yv, f"train on all {D('n_train', ',.0f')} rows", ha="center", va="center", fontsize=9, color=INK); ax.text(last + (end - last) / 2, yv, "predict (no labels)", ha="center", va="center", fontsize=9, color=INK, bbox=dict(fc="white", ec="none", pad=1.2))
    ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows] + ["city holdout", "validation"]); ms = [doy(f"2025-{m:02d}-01") for m in range(1, 13)]; ax.set_xticks([m + 15 for m in ms]); ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    for m in ms[1:]: ax.axvline(m, color="#e4e4e0", lw=0.7, zorder=0)
    ax.set_xlim(0, end); ax.set_ylim(-0.6, ys[0] + 0.6); fclean(ax); ax.tick_params(axis="x", length=0); ax.spines["left"].set_visible(False)
    swatch(ax, 0.0, 1.07, "#9cc0ec", "training window"); swatch(ax, 0.22, 1.07, ORANGE, "two-month test window"); swatch(ax, 0.50, 1.07, "white", "hatched = withheld / no labels")
    fig.tight_layout(pad=0.4); fsave(fig, path, "p4t")

def fig_p4_random(path):
    fig, ax = plt.subplots(figsize=(FW, 2.5)); rows = [r for r in table("p3f_b1_per_origin") if r["model"] == "final"]
    groups = [(r["origin"], float(r["forward_MAE"]), float(r["random_MAE"]), float(r["gap"])) for r in rows]
    for sc, lab in (("common", "R4-R6"), ("pooled", "R1-R6")):
        groups.append((lab, cell("p3f_b1_random_vs_forward", "estimate", scope=sc, contrast="MAE final_forward"), cell("p3f_b1_random_vs_forward", "estimate", scope=sc, contrast="MAE final_random"), cell("p3f_b1_random_vs_forward", "estimate", scope=sc, contrast="gap, candidate-final: random - forward")))
    xs = np.array([0, 1, 2, 3, 4, 5, 6.6, 7.6]); w = 0.36; top = max(g[1] for g in groups)
    for j, (c, idx) in enumerate(((ORANGE, 1), (BLUE, 2))):
        ax.bar(xs + (j - .5) * w, [g[idx] for g in groups], w * 0.93, color=c, zorder=2)
        for x, g in zip(xs + (j - .5) * w, groups): ax.text(x, g[idx] + 3, FN(g[idx], ".0f", "p3f_b1 MAE"), ha="center", fontsize=9, color=INK)
    for x, g in zip(xs, groups): ax.text(x, top * 1.22, FN(g[3], "+.1f", "p3f_b1 gap"), ha="center", fontsize=9.5, color=INK, fontweight="bold")
    ax.text(-0.45, top * 1.34, "gap, random minus forward ($):", fontsize=9, color=MUTE, ha="left")
    ax.set_xticks(xs); ax.set_xticklabels([g[0] for g in groups]); ax.set_ylabel("MAE of candidate-final ($)"); ax.set_ylim(0, top * 1.4); ax.axvline(5.8, color="#c8c8c3", lw=0.8, ls=":"); fclean(ax, "y")
    swatch(ax, 0.55, 0.63, ORANGE, "forward split (true test)"); swatch(ax, 0.55, 0.53, BLUE, "random split (flatters)")
    fig.tight_layout(pad=0.4); fsave(fig, path, "p4r")

def fig_architecture(path):
    fig, ax = plt.subplots(figsize=(FW, 3.5)); ax.set_xlim(0, 100); ax.set_ylim(0, 54); ax.axis("off")
    def box(x, y, w, h, t, fc, ec, bold_first=True, fs=8.6):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=fc, ec=ec, lw=1.1)); lines = t.split("\n")
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, linespacing=1.3, color=INK)
        if bold_first: ax.text(x + w / 2, y + h - 1.6, lines[0], ha="center", va="top", fontsize=fs, fontweight="bold", color=INK);
    def arr(x1, y1, x2, y2, c=INK): ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.1))
    W = 17.0; X = [0.1 + i * 20.7 for i in range(5)]
    def blk(x, y, w, h, head, body, fc, ec, fs=8.4):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=fc, ec=ec, lw=1.1)); ax.text(x + w / 2, y + h - 1.4, head, ha="center", va="top", fontsize=fs + 0.2, fontweight="bold", color=INK)
        ax.text(x + w / 2, y + h - 6.0, body, ha="center", va="top", fontsize=fs, linespacing=1.28, color=INK)
    Y, H = 31, 21
    blk(X[0], Y, W, H, "inputs", "distance\nequipment\nweight, 3 flags\nweekday\ncities, coords", "#fff3d6", "#a67c00")
    blk(X[1], Y, W, H, "1. ridge", "on log rate:\ndistance terms,\nequipment,\nweight, flags,\nweekday", "#e3edf9", BLUE)
    blk(X[2], Y, W, H, "2. city + lane", "effects shrunk\nto the region\nmean; unseen\ncity gets the\nregion mean", "#e3edf9", BLUE)
    blk(X[3], Y, W, H, "3. GBM layer", "LightGBM (Huber)\non out-of-fold\nresiduals only", "#e3edf9", BLUE)
    blk(X[4], Y, W, H, "4. quarter-end", "December\nFlatbed/Reefer:\nhalf-strength\npremium\n(post-hoc)", "#fbe6dc", ORANGE)
    for i in range(4): arr(X[i] + W, Y + H / 2, X[i + 1], Y + H / 2)
    blk(X[1], 12.5, 2 * W + 3, 13.5, "outlier weights", "Huber-style weights: down-weight,\nnever drop; used in every fit", "#fbe6dc", ORANGE)
    ax.text(X[1] + W + 1.5, 15.0, "", fontsize=8)
    blk(X[3], 12.5, 2 * W + 3, 13.5, "prediction", "log-prediction = log(bag mean)\n+ boosted correction (+ quarter-end\nterm); exp gives predicted_rate", "#e2f4ec", AQUA)
    arr(X[1] + W / 2 + 4, 26, X[1] + W / 2 + 4, Y, ORANGE); arr(X[3] + W / 2, Y, X[3] + W / 2, 26)
    ax.add_patch(plt.Rectangle((0.1, 0.6), 99.8, 9.0, fc="#f1f1ee", ec="#8c8c88", lw=1.0)); ax.text(50, 5.1, "validation: forward origins R1-R6, city holdout, validation mix, paired week-block bootstrap;\nevery tuning choice is made inside the training window of each fit (nested time CV)", ha="center", va="center", fontsize=8.6, color=INK, linespacing=1.3)
    ax.text(X[2] + W + 1.5, 19.2, "", fontsize=8); fig.tight_layout(pad=0.2); fsave(fig, path, "arch", audit=False)

def fig_components(path):
    fig = plt.figure(figsize=(FW, 3.0)); ax = fig.add_axes([0.33, 0.15, 0.36, 0.83])
    rows = [("hdr", "Removing the part costs:"), ("E07", "city + lane effects", "E07", "common", BLUE, None), ("E11", "distance terms", "E11", "common", BLUE, None), ("E10", "day of week", "E10", "common", BLUE, None),
            ("hdr", "Adding the part changes MAE:"), ("E06c", "outlier down-weighting", "E06c", "down-weight (C3b)", BLUE, None), ("E21", "residual boosted layer", "E21", "shipped", BLUE, None),
            ("E18", "quarter-end term (POST-HOC)", "E18", "leave-one-quarter-end-out, lambda 0.5", ORANGE, "////"), ("hdr", "Alternative to the stack:"), ("E16", "boosted trees alone (worse)", "E16", "GBM alone vs log-linear (T0)", GREY, None)]
    ys = []; cur = 0.0
    for r in rows:
        ys.append(cur); cur -= 1.45 if r[0] == "hdr" else 1.0
    ys = [y - min(ys) for y in ys]; ticks, labs = [], []
    for y, r in zip(ys, rows):
        if r[0] == "hdr": ax.text(-0.318 / 0.36, y, r[1], transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=9, fontweight="bold", color=INK); continue
        s = [x for x in SER[r[2]] if x["label"] == r[3]][0]; ci_bars(ax, [y], [s["est"]], [s["lo"]], [s["hi"]], [r[4]], hatch=[r[5]]); ticks.append(y); labs.append(r[1])
        ax.text(1.03, y, f"{FN(s['est'], '+.2f', r[2] + ' est')} [{FN(s['lo'], '.2f', r[2] + ' lo')}, {FN(s['hi'], '.2f', r[2] + ' hi')}]", transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=9.5, color=INK, fontweight="bold" if r[0] in ("E07",) else "normal")
    ax.set_yticks(ticks); ax.set_yticklabels(labs, fontsize=9); ax.set_xlim(-12, 15); ax.set_ylim(-0.7, max(ys) + 0.7); ax.set_xlabel("MAE change ($): left = better, right = worse; 95% interval"); fclean(ax, "x"); ax.tick_params(axis="y", length=0)
    fsave(fig, path, "components")

def fig_p6_results(path):
    fig, ax = plt.subplots(figsize=(FW, 2.1)); scopes = [("validation mix (88/12)", "mix"), ("seen-city rows", "seen"), ("new-city rows", "new"), ("common R4-R6", "common"), ("pooled R1-R6", "pooled")]; ys = np.arange(len(scopes))[::-1] * 1.3; h = 0.64; top = 0
    kw = lambda sc, m: dict(model="candidate-v3", ref="B3", scope=sc, subset="all", metric="MAE")
    for y, (lab, sc) in zip(ys, scopes):
        b3 = cell("p3f_headline_paired", "B", **kw(sc, 0)); v3 = cell("p3f_headline_paired", "A", **kw(sc, 0)); top = max(top, b3)
        ax.barh(y + h / 2, b3, 0.5, color=ORANGE, zorder=2); ax.barh(y - h / 2, v3, 0.5, color=BLUE, zorder=2)
        ax.annotate(FN(b3, ".2f", "p3f_headline_paired B"), (b3, y + h / 2), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK); ax.annotate(FN(v3, ".2f", "p3f_headline_paired A"), (v3, y - h / 2), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
        d = lambda c: FT("p3f_headline_paired", c, "+.2f", **kw(sc, 0)); ax.text(1.03, y, f"{d('diff')} [{FT('p3f_headline_paired', 'lo', '.2f', **kw(sc, 0))}, {FT('p3f_headline_paired', 'hi', '.2f', **kw(sc, 0))}]", transform=ax.get_yaxis_transform(), va="center", fontsize=9.5, color=INK, fontweight="bold")
    ax.set_yticks(ys); ax.set_yticklabels([s[0] for s in scopes]); ax.set_ylim(-1.0, ys[0] + 0.8); ax.set_xlim(0, top * 1.18); ax.set_xlabel("MAE ($), lower is better"); fclean(ax, "x"); ax.text(1.03, 1.0, "difference [95% CI]", transform=ax.transAxes, fontsize=9, color=MUTE, va="bottom")
    swatch(ax, 0.0, 1.09, ORANGE, "B3 (baseline)"); swatch(ax, 0.34, 1.09, BLUE, "candidate-v3 (shipped)")
    fig.tight_layout(pad=0.4); fig.subplots_adjust(right=0.70, top=0.90); fsave(fig, path, "p6")

# ------------------------------------------------------------------ page scaffolding for the main body: styles, word budget, references, claim map
B10 = ParagraphStyle("b10", fontName="DV", fontSize=10, leading=13.2, spaceAfter=4)
CAPST = ParagraphStyle("cap", parent=B10, fontSize=10, leading=12.8, textColor=colors.HexColor("#2b2b28"), spaceBefore=1, spaceAfter=6)
MH = ParagraphStyle("mh", parent=B10, fontName="DV-B", fontSize=14, leading=17, textColor=colors.HexColor("#14405a"), spaceAfter=5, spaceBefore=0)
BOXT = ParagraphStyle("boxt", parent=B10, fontSize=10, leading=12.6, spaceAfter=2.2)
CELL9 = ParagraphStyle("c9", parent=B10, fontSize=9.5, leading=11.6, spaceAfter=0)
CELL9B = ParagraphStyle("c9b", parent=CELL9, fontName="DV-B")
CODE9 = ParagraphStyle("code9", parent=B10, fontName="DVM", fontSize=9, leading=11.4, spaceAfter=0)
MH2 = ParagraphStyle("mh2", parent=B10, fontName="DV-B", fontSize=11, leading=13.5, textColor=colors.HexColor("#14405a"), spaceBefore=3, spaceAfter=3)
BIGN = ParagraphStyle("bign", parent=B10, fontName="DV-B", fontSize=20, leading=24, textColor=colors.HexColor("#14405a"), spaceAfter=0)
BIGL = ParagraphStyle("bigl", parent=B10, fontSize=9.5, leading=11.8, spaceAfter=0, textColor=colors.HexColor("#2b2b28"))
WORDS = {}; CLAIMS = []; CUR = {"page": 0, "pg": {}}
def _plain(t): return re.sub(r"<[^>]+>", " ", t).replace("&nbsp;", " ")
def _words(t): return len(_plain(t).split())
def count(kind, t): WORDS.setdefault(CUR["page"], {"running": 0, "caption": 0, "box": 0})[kind] += _words(t)
def REF(i):
    pg = CUR["pg"].get(i, "?")
    lab = f"Appendix B{i[1:]}" if re.fullmatch(r"b\d+", i) else i
    return f'<a href="#{i}" color="#2a78d6">[{lab}, p.{pg}]</a>'
def RUN(t, st=None, claim=True):
    count("running", t)
    if claim: CL(t, [])
    return Paragraph(t, st or B10)
def CL(t, refs): CLAIMS.append(dict(page=CUR["page"], text=" ".join(_plain(t).split()), refs=";".join(refs), has_number=bool(re.search(r"\d", _plain(t)))))
def RUNC(t, refs): CL(t, refs); return RUN(t + " " + " ".join(REF(r) for r in refs), claim=False)
def CLX(t):
    refs = [re.sub(r"Appendix B(\d+)", r"b\1", m) for m in re.findall(r"\[([^,\]]+), p\.", _plain(t))]; CL(t, refs)
def CAP(t, refs):
    plain = _plain(t); assert refs, t
    CLAIMS.append(dict(page=CUR["page"], text=" ".join(plain.split()), refs=";".join(refs), has_number=bool(re.search(r"\d", plain)))); count("caption", t)
    return Paragraph(t + " " + " ".join(REF(r) for r in refs), CAPST)
def BOXP(t, st=None): count("box", t); return Paragraph(t, st or BOXT)
def IMG(path, w=FW, minw=0.8):
    from PIL import Image as PI
    w0, h0 = PI.open(path).size; assert w >= minw * 7.2, (path, w)
    return Image(str(path), width=w * inch, height=w * inch * h0 / w0)
def PAGE(n): CUR["page"] = n
def MAIN_ANCHOR(name, pg, title): return Anchor(name, pg, (title, 0))

# ------------------------------------------------------------------ Phase 3N: storyline main body (flowing pages, one template per section) ----------------------------------
# Layout and prose only: no model, prediction or number changes. Every number printed here is read from the repository's tables through the registering helpers.
# Words, claims and tables are tallied on the page where they are actually drawn (Tally flowables), so the per-page word counts are measured, not assumed.
from reportlab.lib.enums import TA_RIGHT
SEC_NAMES = {"sec1": "1. Overview and approach", "sec2": "2. What the data shows", "sec3": "3. Data quality", "sec4": "4. Validation and split", "sec5": "5. The model", "sec6": "6. Results",
             "sec7": "7. The December chart", "sec8": "8. What this does not show", "sec9": "9. Reproduction"}
CELL9R = ParagraphStyle("c9r", parent=CELL9, alignment=TA_RIGHT); CELL9RB = ParagraphStyle("c9rb", parent=CELL9B, alignment=TA_RIGHT)
EVST = ParagraphStyle("ev", parent=B10, spaceBefore=1, spaceAfter=10)
LISTST = ParagraphStyle("lst", parent=B10, leftIndent=13, bulletIndent=2, spaceAfter=3)
LEDE = ParagraphStyle("lede", parent=B10, fontSize=10.5, leading=14, spaceAfter=6)
fc_ = lambda frame, col, f=".2f": T("g2_flag_counts", col, f, frame=frame)
class Tally(Flowable):
    """Zero-size: adds its words to the page it is drawn on, and stamps that page on the claim it carries."""
    def __init__(self, kind, text, claim=None): super().__init__(); self.kind, self.n, self.claim = kind, _words(text), claim; self.width = self.height = 0
    def wrap(self, aw, ah): return 0, 0
    def draw(self):
        k = self.canv.getPageNumber(); WORDS.setdefault(k, {"running": 0, "caption": 0, "box": 0})[self.kind] += self.n
        if self.claim is not None: self.claim["page"] = k
def nsent(t): return len(re.findall(r"[.!?](?=\s+[A-Z(]|\s*$)", _plain(re.sub(r"^\s*<b>[^<]{1,48}</b>", "", t)).strip()))
def CLD(t, refs):
    d = dict(page=0, text=" ".join(_plain(t).split()), refs=";".join(refs), has_number=bool(re.search(r"\d", _plain(t)))); CLAIMS.append(d); return d
def PR(t, refs=(), st=None):
    assert nsent(t) <= 4, (nsent(t), _plain(t)[:100]); return KeepTogether([Tally("running", t, CLD(t, list(refs))), Paragraph(t, st or B10)])
def NOTE(t, st=None): return KeepTogether([Tally("running", t), Paragraph(t, st or B10)])
def LI(t, refs=()):
    assert nsent(t) <= 3, (nsent(t), _plain(t)[:100]); return KeepTogether([Tally("running", t, CLD(t, list(refs))), Paragraph(t, LISTST, bulletText="•")])
def SOEV(sowhat, refs, claim_refs=()):
    """'So what' sentence and the Evidence line in one block, so the evidence line is never alone on a page."""
    ev = "<b>Evidence:</b> " + " ".join(REF(r) for r in refs); assert nsent(sowhat) <= 4
    return KeepTogether([Tally("running", sowhat, CLD(sowhat, list(claim_refs))), Tally("box", ev), Paragraph(sowhat + "<br/>" + ev, EVST)])
def EVID(refs):
    t = "<b>Evidence:</b> " + " ".join(REF(r) for r in refs); return KeepTogether([Tally("box", t), Paragraph(t, EVST)])
def FIGC(path, cap, refs, w=FW):
    assert refs, cap; d = CLD(cap, list(refs)); return KeepTogether([Tally("caption", cap, d), IMG(path, w), Paragraph(cap + " " + " ".join(REF(r) for r in refs), CAPST)])
def MT(rows, widths, num=(), extra=None, space=6, title=None):
    """Main-body evidence table: header row styled, 9.5 pt, numeric columns right-aligned."""
    cells = [[Paragraph(c, (CELL9RB if j in num else CELL9B) if i == 0 else (CELL9R if j in num else CELL9)) for j, c in enumerate(r)] for i, r in enumerate(rows)]
    t = Table(cells, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e6eef3")), ("LINEBELOW", (0, 0), (-1, 0), 0.7, colors.HexColor("#14405a")), ("LINEBELOW", (0, 1), (-1, -1), 0.4, colors.HexColor("#c8c8c3")),
                           ("TOPPADDING", (0, 0), (-1, -1), 2.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6), ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)] + (extra or [])))
    return KeepTogether(([P(title, MH2)] if title else []) + [Tally("box", " ".join(" ".join(r) for r in rows)), t, Spacer(1, space)])
def SECTION(pg, key, brk=2.2):
    return ([CondPageBreak(brk * inch)] if brk else []) + [MAIN_ANCHOR(key, pg, SEC_NAMES[key]), P(SEC_NAMES[key], MH)]
def LINK(k, pg, label=None): return f'<a href="#{k}" color="#2a78d6">{label or k}</a>'
def SECL(pg, k): return f'<a href="#sec{k}" color="#2a78d6">section {k}, p.{pg.get(f"sec{k}", "?")}</a>'
def ev3(i): return f"{EVC(i, 'estimate', '+.2f')} [{EVC(i, 'ci_lo', '.2f')}, {EVC(i, 'ci_hi', '.2f')}]"
E06A_PCT = lambda: X(100 * float(row('p3f_evidence', id='E06a')['estimate']), '.0f', '100 x pooled share of squared error (E06a)', 'reports/tables/p3f_evidence.csv', key='E06a_pct')

# ---------------------------------------------------------------- page 1: overview and map
def mp1(pg):
    per_o = [float(row("p3f_headline_paired", model="candidate-v3", ref="B3", scope=k, subset="all", metric="MAE")["diff"]) for k in ("R1", "R2", "R3", "R4", "R5", "R6")]
    fig_p1(PF / "p3l_p1.png")
    over = (f"I predicted <i>posted_rate</i> for {D('n_val', ',.0f')} loads dated {D('val_first')} to {D('val_last')} from {D('n_train', ',.0f')} labelled loads. No validation labels exist, so I built a time-forward validation with cities withheld. "
            f"Candidate-v3 has a validation-mix MAE of ${HS('mix_MAE', 'candidate-v3')} against ${HS('mix_MAE', 'B3')} for the baseline B3 (paired difference {HCI('candidate-v3', 'B3', 'mix')}, 95% week-block bootstrap), and it is better at all six rolling origins.")
    assert _words(over) <= 90, _words(over)
    S = [MAIN_ANCHOR("sec1", pg, SEC_NAMES["sec1"]), Anchor("contents", pg), P("Freight rate prediction: validation approach, model and evidence", TITLE), Spacer(1, 4), PR(over, ["b2", "b5"], LEDE)]
    cw = [2.75 * inch, 2.45 * inch, 2.0 * inch]; kv = lambda c: HP(c, "+.2f", model="candidate-v3", ref="B3", scope="mix")
    big = [[Paragraph(f"{HS('mix_MAE', 'candidate-v3')} vs {HS('mix_MAE', 'B3')}", BIGN), Paragraph(kv("diff"), BIGN), Paragraph("all six", BIGN)],
           [Paragraph("validation-mix MAE ($): candidate-v3 vs the B3 baseline", BIGL), Paragraph(f"[{HP('lo', '+.2f', model='candidate-v3', ref='B3', scope='mix')}, {HP('hi', '+.2f', model='candidate-v3', ref='B3', scope='mix')}] paired difference, 95% week-block bootstrap", BIGL),
            Paragraph(f"origins R1-R6: better at every one (differences {X(min(per_o), '.2f', 'min over R1-R6 of candidate-v3 minus B3 MAE', 'reports/tables/p3f_headline_paired.csv')} to {X(max(per_o), '.2f', 'max over R1-R6 of candidate-v3 minus B3 MAE', 'reports/tables/p3f_headline_paired.csv')})", BIGL)]]
    txt = " ".join(c.text for r in big for c in r); d = CLD(f"{_plain(big[0][0].text)}; {_plain(big[0][1].text)} {_plain(big[1][1].text)}; {_plain(big[1][2].text)}", ["b5"])
    t = Table(big, colWidths=cw); t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#eef3f8")), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 6), ("TOPPADDING", (0, 0), (-1, 0), 7), ("BOTTOMPADDING", (0, 1), (-1, 1), 7), ("LINEAFTER", (0, 0), (1, -1), 2.5, colors.white)]))
    S += [KeepTogether([Tally("box", txt, d), t]), Spacer(1, 7),
          FIGC(PF / "p3l_p1.png", "Forward MAE at each rolling origin, on identical test rows: candidate-v3 (lower is better) is below B3 every time, and the gap is largest where prices were still moving.", ["E15", "b5"])]
    sp = lambda ids: [pg.get(i, 0) for i in ids]
    def prow(sec, name, brief, ids):
        pgs = [p for p in sp(ids) if p]; rng = f"p.{min(pgs)}" if pgs and min(pgs) == max(pgs) else (f"p.{min(pgs)} to p.{max(pgs)}" if pgs else "")
        return [f'<a href="#{sec}" color="#2a78d6">{name}, p.{pg.get(sec, "?")}</a>', brief, " ".join(LINK(i, pg, i if not i.startswith("b") else f"B{i[1:]}") for i in ids) + f" ({rng})"]
    rows = [["Section (main body = the story)", "Answers the brief item", "Proof in the appendix (the evidence)"],
            [f'<a href="#sec1" color="#2a78d6">1. Overview and approach, p.1-2</a>', "task, headline, how I worked", f'{LINK("index", pg, "claim index")} (p.{pg.get("index", "?")})'],
            prow("sec2", "2. What the data shows", "key findings from exploring the data", ["D1", "D2", "D3", "D4", "D5", "b1"]),
            prow("sec3", "3. Data quality", "data-quality issues and how I addressed them", ["E06a", "E06c", "E08", "b2"]),
            prow("sec4", "4. Validation and split", "training and validation approach, with the split", ["E13", "E14", "b3"]),
            prow("sec5", "5. The model", "reasoning behind the chosen model", ["E07", "E16", "E18", "b4"]),
            prow("sec6", "6. Results", "results with confidence intervals", ["E15", "E23", "b5", "b6", "b7"]),
            prow("sec7", "7. The December chart", "the fixed December chart", ["E19", "E20", "b9"]),
            prow("sec8", "8. What this does not show", "risks and limits", ["E21", "E22", "b10"]),
            prow("sec9", "9. Reproduction", "code walkthrough and how to run it", ["b11"])]
    S += [Spacer(1, 2), P("How this report is organised", MH2), PR("The main body is the story; the appendix is the evidence. Every section ends with links to its proof panels.", [], B10),
          MT(rows, [2.55 * inch, 2.3 * inch, 2.35 * inch], space=2)]
    return S

# ---------------------------------------------------------------- page 2: the problem and my approach
def mp2(pg):
    S = [MAIN_ANCHOR("approach", pg, "The problem and my approach"), P("The problem and my approach", MH)]
    S += [P("The task in numbers", MH2)]
    rows = [["", "training file", "validation file"],
            ["loads and dates", f"{D('n_train', ',.0f')} loads, {D('train_first')} to {D('train_last')}", f"{D('n_val', ',.0f')} loads, {D('val_first')} to {D('val_last')}, no labels"],
            ["cities", f"{D('n_cities_train')} cities", f"{D('n_new_cities')} cities never seen in training ({D('new_city_share_pct', '.1f')}% of rows)"],
            ["lanes", f"{D('n_lanes_train', ',.0f')} lanes, median {B2V('median_lane_rows', '.0f')} loads per lane", f"{D('val_unseen_lane_pct', '.1f')}% of rows on lanes absent from training"],
            ["weight issues", f"negative {fc_('train_test', 'weight_was_negative_pct')}%, missing {fc_('train_test', 'weight_missing_pct')}%", f"negative {fc_('validation', 'weight_was_negative_pct')}%, missing {fc_('validation', 'weight_missing_pct')}%"],
            ["outliers", f"{D('n_outliers', ',.0f')} rows ({D('outlier_share_pct', '.2f')}%) with rate per mile above 4", "not measurable: no labels"]]
    S += [MT(rows, [1.2 * inch, 2.9 * inch, 3.1 * inch]), P("What makes this hard", MH2)]
    S += [LI(f"<b>The validation file is the future.</b> It runs from {D('val_first')} to {D('val_last')}, after every training row, and has no labels, so a random split would not measure the task.", ["b3"]),
          LI(f"<b>Unseen cities.</b> {D('new_city_share_pct', '.1f')}% of the validation rows touch {D('n_new_cities')} cities that never appear in training, so the model must price a city it has not seen.", ["E08", "b2"]),
          LI(f"<b>A few labels dominate squared error.</b> The {D('n_outliers', ',.0f')} outlier rows carry about {E06A_PCT()}% of the squared error, so I score by absolute error and guard the rest.", ["E06a"]), Spacer(1, 4)]
    S += [P("My approach in five steps", MH2), PR("I worked in this order, and the report follows it. Each step ends with a decision that the next step uses.", [])]
    steps = [("1", "Explore", "what the loads show", "sec2"), ("2", "Clean", "find and handle data problems", "sec3"), ("3", "Build a time-forward validation ruler", "forward origins, cities withheld", "sec4"),
             ("4", "Choose and test the model", "pre-registered comparisons", "sec5"), ("5", "Check the risks", "level, limits, what is not proven", "sec8")]
    w, aw = 1.28 * inch, 0.2 * inch; cells = [[], [], [], []]
    for i, (n, name, sub, sec) in enumerate(steps):
        for r, c in enumerate((Paragraph(f"<font color='white'>{n}</font>", ParagraphStyle("stn", parent=B10, fontName="DV-B", alignment=1, textColor=colors.white, spaceAfter=0)), Paragraph(f"<b>{name}</b>", ParagraphStyle("stm", parent=CELL9, alignment=1)),
                               Paragraph(sub, ParagraphStyle("sts", parent=CELL9, alignment=1, textColor=colors.HexColor("#2b2b28"))), Paragraph(f'<a href="#{sec}" color="#2a78d6">section {sec[3:]}, p.{pg.get(sec, "?")}</a>', ParagraphStyle("stl", parent=CELL9, alignment=1)))):
            cells[r].append(c)
            if i < 4: cells[r].append(Paragraph("▶" if r == 1 else "", ParagraphStyle("arr", parent=CELL9, alignment=1, textColor=colors.HexColor("#14405a"))))
    ft = Table(cells, colWidths=[w, aw] * 4 + [w]); sty = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
    for i in range(5): sty += [("BACKGROUND", (2 * i, 0), (2 * i, 0), colors.HexColor("#14405a")), ("BACKGROUND", (2 * i, 1), (2 * i, 3), colors.HexColor("#eef3f8"))]
    ft.setStyle(TableStyle(sty)); S += [KeepTogether([Tally("box", " ".join(c.text for r in cells for c in r if hasattr(c, "text"))), ft]), Spacer(1, 6)]
    S += [NOTE(f"The December chart and the limits follow in {SECL(pg, 7)} and {SECL(pg, 8)}; {SECL(pg, 9)} gives the commands to reproduce every number.")]
    return S

# ---------------------------------------------------------------- section 2: what the data shows
def mp_data(pg):
    for k, fn in (("p2a", fig_p2a), ("p2b", fig_p2b), ("p2c", fig_p2c), ("p2d", fig_p2d)): fn(PF / f"p3l_{k}.png")
    peak = max(float(r['rate_effect_pct_vs_mon']) for r in table('p3i_weekday')) - min(float(r['rate_effect_pct_vs_mon']) for r in table('p3i_weekday'))
    ci2 = lambda i, f="+.2f": f"{EVC(i, 'estimate', f)} [{EVC(i, 'ci_lo', '.2f')}, {EVC(i, 'ci_hi', '.2f')}]"
    pr = lambda i: f"{LINK(i, pg, i)}, p.{pg.get(i, '?')}"
    S = [PageBreak()] + SECTION(pg, "sec2", 0)
    S += [PR("<b>Question.</b> What do the raw loads say about price, and which of it should the model use?", []),
          PR("<b>What I did.</b> I summarised rate per mile by distance and equipment, fitted a weekly effect inside calendar weeks, and compared market_index across dates and files. Each panel has a proof panel in the appendix.", ["D1", "D2", "D3"]),
          FIGC(PF / "p3l_p2a.png", f"Longer hauls cost less per mile (Dry Van ${RPM('Dry Van', 'up to 300')} for {FL('up to 300')} miles, ${RPM('Dry Van', 'over 2,000')} for {FL('over 2,000')} miles), and Flatbed and Reefer cost {KVT('p3i_regression', 'flatbed_pct', '.0f')}% and {KVT('p3i_regression', 'reefer_pct', '.0f')}% more at equal distance and weight.", ["D1"]),
          FIGC(PF / "p3l_p2b.png", f"City and lane effects are the biggest lever: removing them costs {ci2('E07', '.2f')} dollars of MAE, although each city's own effect is small and shrinking barely moves it, while lane effects shrink a lot.", ["E07"]),
          FIGC(PF / "p3l_p2c.png", f"market_index is a date signal, so it is not used: the slow version made late forecasts worse ({ci2('E01')} dollars of MAE at R4-R6).", ["D3", "E01"]),
          FIGC(PF / "p3l_p2d.png", f"The rate has a weekly cycle of about {X(peak, '.0f', 'peak minus trough of the weekday rate effect', 'reports/tables/p3i_weekday.csv')} percent (lowest Monday and Sunday); market_index swings far more, so day-of-week stays in the model.", ["D2"])]
    rows = [["finding", "modelling decision", "proof"],
      [f"<b>Distance and equipment.</b> Rate per mile falls with distance; Flatbed {KVT('p3i_regression', 'flatbed_pct', '+.1f')}% and Reefer {KVT('p3i_regression', 'reefer_pct', '+.1f')}% above Dry Van.", "Model log rate on log distance, equipment and weight.", pr("D1")],
      [f"<b>The curve bends.</b> Local log-log slope {KVT('p3i_regression', 'slope_p05', '.3f')} at {KVT('p3i_regression', 'dist_p05', ',.0f')} miles, {KVT('p3i_regression', 'slope_p95', '.3f')} at {KVT('p3i_regression', 'dist_p95', ',.0f')} miles.", f"Squared log distance; removing it costs {EVCI('E11')}.", pr("E11")],
      [f"<b>City and lane.</b> {B2V('n_cities', '.0f')} small city effects; lanes noisier (median {B2V('median_lane_rows', '.0f')} loads).", "Keep cities, shrink lanes toward their region.", pr("E07")],
      [f"<b>Weekly pattern.</b> Thursday is {T('p3i_weekday', 'rate_effect_pct_vs_mon', '+.2f', weekday='Thu')}% above Monday in the same week.", "Day-of-week dummies go in.", pr("D2")],
      [f"<b>market_index.</b> {X(100 * float(row('p3i_mi_summary', key='train_between_date_share')['value']), '.1f', '100 x training between-date share of market_index variance', 'reports/tables/p3i_mi_summary.csv')}% of its variance is between dates.", f"Not a feature; it costs {EVCI('E01')} MAE late.", pr("D3")],
      [f"<b>Train versus validation.</b> A classifier separates the files with AUC {T('g5_adversarial_auc', 'AUC', '.3f', feature_set='all features (no date)')}; {T('g5_adversarial_auc', 'AUC', '.3f', feature_set='minus MI, QS, geo (distance/equip/weight only)')} on distance, equipment and weight.", "The shift sits in market_index and quote_signal; both stay out.", pr("D4")],
      [f"<b>December chart lane.</b> {D('dec_lane_rows_train')} training rows, {KVT('p3i_dec_lane_summary', 'month_rows_min', '.0f')} to {KVT('p3i_dec_lane_summary', 'month_rows_max', '.0f')} per month.", "Chart level is the training level plus weekday, not the lane's rows.", pr("D5")]]
    S += [MT(rows, [3.5 * inch, 2.5 * inch, 1.2 * inch], title="Finding to modelling decision")]
    S += [PR(f"<b>What I found.</b> City and lane effects are the largest single lever ({ci2('E07', '.2f')} MAE if removed), the weekly cycle is real but small, and market_index carries a date signal, not a load signal.", ["E07", "D2", "D3"]),
          SOEV("<b>So what.</b> I model log rate on distance, equipment, weight and weekday, keep city and lane effects, and leave market_index and quote_signal out.", ["D1", "D2", "D3", "D4", "D5", "b1"], [])]
    return S

# ---------------------------------------------------------------- section 3: data quality
def mp_quality(pg):
    for k, fn in (("p3a", fig_p3a), ("p3b", fig_p3b), ("p3c", fig_p3c)): fn(PF / f"p3l_{k}.png")
    cq = lambda q, col: T("g3_ratio_quantiles", col, ".2f", quantile=q)
    pmin = min(float(r["p"]) for r in table("g2_flag_informativeness") if r["flag"] in ("weight_was_negative", "weight_missing", "market_index_missing")); pmax = max(float(r["p"]) for r in table("g2_flag_informativeness") if r["flag"] in ("weight_was_negative", "weight_missing", "market_index_missing"))
    ulmin = X(100 * min(float(r['unseen_lane_share']) for r in table('g1_unseen_lane_and_outlier_share') if r['fold'] in ('A', 'B', 'C', 'R1', 'R2', 'R3', 'R4', 'R5')), '.2f', 'min unseen-lane share over the Phase 0 test folds', 'reports/tables/g1_unseen_lane_and_outlier_share.csv', key='ul_min')
    ulmax = X(100 * max(float(r['unseen_lane_share']) for r in table('g1_unseen_lane_and_outlier_share') if r['fold'] in ('A', 'B', 'C', 'R1', 'R2', 'R3', 'R4', 'R5')), '.2f', 'max unseen-lane share over the Phase 0 test folds', 'reports/tables/g1_unseen_lane_and_outlier_share.csv', key='ul_max')
    pr = lambda i: f"{LINK(i, pg, i if not i.startswith('b') else 'Appendix B' + i[1:])}, p.{pg.get(i, '?')}"
    S = SECTION(pg, "sec3")
    S += [PR("<b>Question.</b> Which problems in the labels and features could mislead the model or the validation?", []),
          PR("<b>What I did.</b> I counted outliers, odd weights and unseen cities in both files, and tested whether each problem is predictable or informative. The three figures show what I did about each.", ["b2"]),
          FIGC(PF / "p3l_p3a.png", f"<b>Outliers.</b> I kept the {D('n_outliers', ',.0f')} outlier loads ({D('outlier_share_pct', '.2f')}% of rows, about {E06A_PCT()}% of the squared error; no feature predicts them, AUC {EV('E06b', f='.2f')}) and down-weighted them, because dropping them costs MAE and down-weighting saves it.", ["E06a", "E06b", "E06c"]),
          FIGC(PF / "p3l_p3b.png", f"<b>Weights.</b> They get absolute value, three flags and a median fill; the validation file is dirtier ({fc_('validation', 'weight_was_negative_pct')}% negative weights against {fc_('train_test', 'weight_was_negative_pct')}%), so the model sees the flags and nothing is imputed from labels.", ["b2"]),
          FIGC(PF / "p3l_p3c.png", f"<b>Unseen cities.</b> An unseen city gets its region's average effect, and a city holdout ({CONST('src/split.py', 'N_NEW_CITIES')} cities, {CONST('src/split.py', 'N_HOLDOUT_REPEATS')} repeats) is part of the validation, because {D('n_new_cities')} cities in {D('new_city_share_pct', '.2f')}% of validation rows never appear in training.", ["E08", "b2"])]
    rows = [["issue", "counts", "what I did"],
      ["Label outliers", f"{D('n_outliers', ',.0f')} of {D('n_train', ',.0f')} rows ({D('outlier_share_pct', '.2f')}%); median rate {cq(0.5, 'ratio_outliers')} times a baseline", "Kept and down-weighted; dropping is worse."],
      ["Weight field", f"negative {fc_('train_test', 'weight_was_negative_pct')}%, capped {fc_('train_test', 'weight_at_cap_pct')}%, missing {fc_('train_test', 'weight_missing_pct')}%", f"Absolute value, flags, median fill; the cap flag carries price information ({T('g2_cap_flag_conditional_on_weight', 'cap_pct_effect', '+.1f', model='cap flag, no weight control')}% before weight control), so it stays."],
      ["Validation dirtier", f"negative {fc_('validation', 'weight_was_negative_pct')}% vs {fc_('train_test', 'weight_was_negative_pct')}%; missing {fc_('validation', 'weight_missing_pct')}% vs {fc_('train_test', 'weight_missing_pct')}%", "Same cleaning for both; the flags are model inputs."],
      ["Unseen cities and lanes", f"{D('n_new_cities')} cities, {D('n_val_touching_new', ',.0f')} rows ({D('new_city_share_pct', '.2f')}%); {D('val_unseen_lane_pct', '.2f')}% of rows on unseen lanes (test folds {ulmin}% to {ulmax}%)", "Region fallback; city holdout in the validation."],
      ["Train vs validation shift", f"AUC {T('g5_adversarial_auc', 'AUC', '.3f', feature_set='all features (no date)')}; {T('g5_adversarial_auc', 'AUC', '.3f', feature_set='minus MI, QS, geo (distance/equip/weight only)')} on distance, equipment and weight", "market_index and quote_signal are not used."],
      ["Unreliable coordinates", f"Allentown is {T('p4_new_validation_cities', 'km1', '.1f', city='Allentown')} km from New York; the other new cities {X(min(NEARKM), '.0f', 'min km to nearest known city over the new cities other than Allentown and Laredo', 'reports/tables/p4_new_validation_cities.csv')} to {X(max(NEARKM), '.0f', 'max km to nearest known city over the new cities other than Allentown and Laredo', 'reports/tables/p4_new_validation_cities.csv')} km from a known city", "Coordinates only assign cities to six regions."],
      ["December chart rows", f"{D('n_dec')} rows without market_index or quote_signal; lane has {D('dec_lane_rows_train')} training rows", "Level is training level plus weekday."]]
    S += [MT(rows, [1.35 * inch, 3.25 * inch, 2.6 * inch], title="Issue, counts and what I did")]
    S += [PR(f"<b>What I found.</b> The validation file is dirtier than training, and the label outliers carry {E06A_PCT()}% of the squared error without being predictable. The flags for negative, missing and market-index-missing values carry no price information (p from {X(pmin, '.2f', 'min p over the three flags', 'reports/tables/g2_flag_informativeness.csv')} to {X(pmax, '.2f', 'max p over the three flags', 'reports/tables/g2_flag_informativeness.csv')}).", ["b2", "E06a"]),
          SOEV("<b>So what.</b> I clean both files the same way, keep the flags as inputs, down-weight the outliers, and score by absolute error.", ["E06a", "E06b", "E06c", "E08", "b2"], [])]
    return S

# ---------------------------------------------------------------- section 4: validation and split
def mp_valid(pg):
    fig_p4_timeline(PF / "p3l_p4t.png"); fig_p4_random(PF / "p3l_p4r.png")
    m22 = len(table("p3b_family_results")); m4 = len(table("p3c_family_vs_R"))
    reg_m22 = X(m22, ".0f", "rows of p3b_family_results (registered challengers)", "reports/tables/p3b_family_results.csv"); reg_m4 = X(m4, ".0f", "rows of p3c_family_vs_R (registered family)", "reports/tables/p3c_family_vs_R.csv")
    nrow = lambda s: T("p3f_b1_random_vs_forward", "n_rows", ",.0f", scope=s, contrast="MAE final_forward")
    S = SECTION(pg, "sec4") + [Anchor("origins", pg)]
    S += [PR("<b>Question.</b> How do I measure a model for a future it has never seen, partly in cities it has never seen?", []),
          PR("<b>Purpose.</b> The validation file is the future of the training series, partly in unseen cities. So the ruler has to be time-forward, with cities withheld, and paired by week.", ["b3"]),
          FIGC(PF / "p3l_p4t.png", "Six expanding training windows, each tested on the next two months, then the real task: train on all labelled rows, predict November and December.", ["b3"]),
          LI(f"<b>Rolling origins.</b> I train on every row before an origin and test on the next two months, six times (R1-R6, origins {D('R1_origin')} to {D('R6_origin')}); everything tuned is tuned inside the training window.", ["b3"]),
          LI(f"<b>Scopes.</b> <i>Common</i> is R4-R6, where every strategy is feasible ({nrow('common')} test rows); <i>pooled</i> is R1-R6 ({nrow('pooled')} rows).", ["b3"]),
          LI(f"<b>City holdout.</b> At R4-R6 I withhold {CONST('src/split.py', 'N_NEW_CITIES')} cities, {CONST('src/split.py', 'N_HOLDOUT_REPEATS')} times over, and score the rows that touch them.", ["b3"]),
          LI(f"<b>The 88/12 mix.</b> Seen-city and new-city rows are weighted {CONST('src/split.py', 'VAL_SEEN_SHARE', '.4f')} and {CONST('src/split.py', 'VAL_NEW_SHARE', '.4f')}, like the validation file; this mix is the primary score.", ["b3"]),
          LI("<b>Metric policy.</b> MAE is primary because outlier labels dominate squared error; MedAPE and RMSE are guards, so no candidate may buy MAE with a worse MedAPE or a significantly worse RMSE.", ["E06a", "b3"]),
          LI(f"<b>Paired week-block bootstrap.</b> Both models see the same resampled weeks; {CONST('src/stats.py', 'N_BOOT')} resamples give 95% percentile intervals.", ["b3"]), Spacer(1, 4),
          FIGC(PF / "p3l_p4r.png", f"A random split flatters the model by {RVCI('gap, candidate-final: random - forward', 'pooled')} dollars over R1-R6, almost all at the early origins; at R4-R6 the gap is only {RV('gap, candidate-final: random - forward', 'common', f='+.2f')}.", ["E13", "b3"]),
          PR(f"<b>What was fixed before test scoring, and what was not.</b> Phases 1-2C were exploratory: I wrote adoption rules down, but the experiments were not pre-registered. Phases 3B (a family of {reg_m22} challengers) and 3C (a family of {reg_m4} combinations) were pre-registered, with Holm-adjusted p-values. I chose the structure while looking at the same six origins, so R1-R6 is development evidence, and no validation label exists.", ["b3", "E14"]),
          SOEV("<b>So what.</b> I trust time-forward numbers with their intervals and treat any random-split number as optimistic.", ["E13", "E14", "b3"], [])]
    return S

# ---------------------------------------------------------------- section 5: the model
def mp_model(pg):
    fig_architecture(PF / "p3l_arch.png"); fig_components(PF / "p3l_comp.png")
    S = SECTION(pg, "sec5")
    S += [PR("<b>Question.</b> Which parts does the model need, and what is each one worth?", []), IMG(PF / "p3l_arch.png"), Spacer(1, 3), P("Why each part", MH2),
          LI("<b>Log rate.</b> Prices move in percentages, so the model predicts the log of the rate.", ["b4"]),
          LI("<b>Ridge.</b> A ridge regression on log distance, equipment, weight, three weight flags and weekday gives the base price.", ["b4"]),
          LI(f"<b>City and lane effects.</b> Each effect is shrunk toward its region, because a lane has a median of only {B2V('median_lane_rows', '.0f')} loads; an unseen city gets its region's mean.", ["E07"]),
          LI("<b>Outlier weights.</b> Huber-style weights down-weight outlier rows in every fit and never drop them.", ["E06c"]),
          LI("<b>Boosted residual layer.</b> A LightGBM layer learns only what is left, from out-of-fold residuals, so no label feeds its own correction.", ["E16", "E21"]),
          LI("<b>Quarter-end term.</b> A half-strength premium for December Flatbed and Reefer loads; it is post-hoc and marked so.", ["E18"]),
          LI("<b>December level.</b> The chart level is the training level (persistence) plus the weekday cycle.", ["E19"]), Spacer(1, 4),
          FIGC(PF / "p3l_comp.png", "City and lane effects are worth the most; the boosted layer helps a little, and boosted trees alone are worse than the structure. Parts are not additive and were measured at different phases; the quarter-end term is post-hoc.", ["E07", "E16", "E18", "b4"])]
    pr = lambda i: f"{LINK(i, pg, i)}, p.{pg.get(i, '?')}"
    rows = [["idea", "measured change in MAE, $ [95% CI]", "decision", "proof"],
      ["market_index, slow version", f"adding it: {ev3('E01')} (worse)", "dropped", pr("E01")],
      ["quote_signal", "correlation check only; almost no signal beyond noise", "not used (partial proof)", pr("E05")],
      ["boosted trees alone", f"adding them alone: {SC('E16', 'GBM alone vs log-linear (T0)')} (worse)", "rejected; layer on residuals adopted", pr("E16")],
      ["dropping vs down-weighting outliers", f"down-weighting vs keeping: {ev3('E06c')} (better); dropping is worse", "down-weight", pr("E06c")],
      ["recency windows", f"recency weights: {ev3('E12')} (a tie)", "expanding window", pr("E12")],
      ["day-of-week dummies", f"adding them: {ev3('E04')} (better)", "keep", pr("E04")],
      ["bag of region partitions", f"removing it costs {SC('E11b', 'MAE gain of the bag (common)')}", "adopted as an order fix", pr("E11b")],
      ["quarter-end term", f"leave-one-quarter-end-out: {ev3('E18')}", "kept at half strength; post-hoc", pr("E18")]]
    S += [MT(rows, [1.55 * inch, 2.75 * inch, 1.7 * inch, 1.2 * inch], title="What I tried and what I decided")]
    S += [PR(f"<b>What I found.</b> Removing city and lane effects costs {ev3('E07')} dollars of MAE, far more than any other part; the boosted layer adds a little ({SC('E21', 'shipped')} on top of the weighted base).", ["E07", "E21"]),
          SOEV("<b>So what.</b> The shipped model is the simple structure plus two small, tested layers, and the one post-hoc term is flagged as such.", ["E07", "E16", "E18", "E21", "b4"], [])]
    return S

# ---------------------------------------------------------------- section 6: results
def mp_results(pg):
    fig_p6_results(PF / "p3l_p6.png")
    S = [PageBreak()] + SECTION(pg, "sec6", 0)
    S += [PR("<b>Question.</b> How much better is candidate-v3 than the baseline, and where is it weakest?", ["b5"]),
          FIGC(PF / "p3l_p6.png", "Candidate-v3 beats B3 on all five scopes, with every interval excluding zero; RMSE and R-squared move little because the outlier rows dominate squared error.", ["b6", "b5"])]
    cols = [("MAE", ".2f"), ("RMSE", ".2f"), ("R2", ".3f"), ("MedAPE", ".2f"), ("MAE_excl", ".2f")]
    rows = [["scope", "model", "MAE ($)", "RMSE ($)", "R-squared", "MedAPE (%)", "MAE excl. outliers ($)"]]
    for lab, sc in (("validation mix (88/12)", "mix"), ("common R4-R6", "common"), ("pooled R1-R6", "pooled")):
        rows.append([lab, "B3"] + [SMV(sc, m, "B3", f) for m, f in cols]); rows.append(["", "candidate-v3"] + [SMV(sc, m, "v3", f) for m, f in cols])
    sh = lambda col: X(100 * float(row("p3k_outlier_share", model="candidate-v3", scope="common")[col]), ".1f", f"100 x {col} of candidate-v3, common scope (p3k_outlier_share)", "reports/tables/p3k_outlier_share.csv")
    S += [MT(rows, [1.6 * inch, 1.05 * inch, 0.8 * inch, 0.85 * inch, 0.9 * inch, 0.9 * inch, 1.1 * inch], num=(2, 3, 4, 5, 6), space=3, title="Standard metrics"),
          PR(f"RMSE and R-squared barely separate the models (validation-mix R-squared {SMV('mix', 'R2', 'v3', '.3f')} against {SMV('mix', 'R2', 'B3', '.3f')}), because the {X(100 * float(row('p3k_outlier_share', model='candidate-v3', scope='common')['share_of_rows']), '.1f', '100 x share_of_rows of candidate-v3, common scope (p3k_outlier_share)', 'reports/tables/p3k_outlier_share.csv')}% of rows with rate per mile above 4 carry {sh('share_of_squared_error')}% of the squared error. MAE, MedAPE and MAE without the outlier rows all favour candidate-v3, with intervals that exclude zero.", ["b6"])]
    pick = [("equipment", "Dry Van", "Dry Van"), ("equipment", "Flatbed", "Flatbed"), ("equipment", "Reefer", "Reefer"), ("distance band (miles)", "up to 300", "up to 300 miles"), ("distance band (miles)", "over 2,000", "over 2,000 miles"),
            ("city holdout (R4-R6, 10 repeats)", "seen-city rows", "seen-city rows"), ("city holdout (R4-R6, 10 repeats)", "new-city rows", "new-city rows")]
    rows = [["slice (common R4-R6)", "rows", "B3 MAE ($)", "v3 MAE ($)", "difference [95% CI]", "v3 error, % of mean rate"]]
    for kind, lv, lab in pick: rows.append([lab, WB(kind, lv, "n", ",.0f"), WB(kind, lv, "B3_MAE"), WB(kind, lv, "v3_MAE"), WBCI(kind, lv), WB(kind, lv, "v3_MAE_pct_mean_rate", ".1f") + "%"])
    pcts = [float(r["v3_MAE_pct_mean_rate"]) for r in table("p3k_where_bad") if r["kind"] == "distance band (miles)"]
    nc, sc_ = "city holdout (R4-R6, 10 repeats)", "city holdout (R4-R6, 10 repeats)"
    S += [MT(rows, [1.7 * inch, 0.65 * inch, 0.9 * inch, 0.9 * inch, 1.75 * inch, 1.3 * inch], num=(1, 2, 3, 5), space=3, title="Where the model does badly"),
          PR(f"The model beats B3 in every one of the {X(len(WBROWS), '.0f', 'rows of p3k_where_bad', 'reports/tables/p3k_where_bad.csv')} slices; the full table, with month slices, is in {REF('b7')}. Long hauls have the largest dollar errors (${WB('distance band (miles)', 'over 2,000', 'v3_MAE')} over 2,000 miles against ${WB('distance band (miles)', 'up to 300', 'v3_MAE')} up to 300), but relative to the mean rate the error is {X(min(pcts), '.1f', 'min v3_MAE_pct_mean_rate over the distance bands', 'reports/tables/p3k_where_bad.csv')}% to {X(max(pcts), '.1f', 'max v3_MAE_pct_mean_rate over the distance bands', 'reports/tables/p3k_where_bad.csv')}% in every band. "
             f"New-city rows have a slightly larger error (${WB(nc, 'new-city rows', 'v3_MAE')} against ${WB(sc_, 'seen-city rows', 'v3_MAE')} for seen cities) and a smaller gain, so the model still works on cities it has not seen.", ["b7", "E23"]),
          SOEV("<b>So what.</b> The improvement is broad, not driven by one slice.", ["b5", "b6", "b7", "E15", "E23"], [])]
    return S

# ---------------------------------------------------------------- section 7: the December chart
def mp_dec(pg):
    dec = list(csv.DictReader(open(ROOT / "outputs" / "candidate_v3" / "december_chart_inputs.csv"))); d0 = dec[0]; pr_ = [float(x["predicted_rate"]) for x in dec]
    f_ = "outputs/candidate_v3/december_chart_inputs.csv"
    cyc = X(max(pr_) - min(pr_), ".0f", "max minus min of December predictions", f_); dist = X(float(d0["distance"]), ".0f", "distance of the December chart rows", f_); wt = X(float(d0["weight"]), ",.0f", "weight of the December chart rows", f_)
    lo_, hi_ = X(min(pr_), ".2f", "min of predicted_rate in outputs/candidate_v3/december_chart_inputs.csv", f_), X(max(pr_), ".2f", "max of predicted_rate in outputs/candidate_v3/december_chart_inputs.csv", f_)
    rms = float(jload("p3c_v3_level_band.json")["rms_pct"]); band = X(rms / 100 * float(np.mean(pr_)), ".0f", "RMS level error x mean December prediction", "reports/tables/p3c_v3_level_band.json; outputs/candidate_v3/december_chart_inputs.csv")
    S = [PageBreak()] + SECTION(pg, "sec7", 0)
    S += [PR("<b>Question.</b> What does the model predict for the fixed December lane, and how far can I trust the level?", []),
          FIGC(ROOT / "outputs" / "candidate_v3" / "scorer_results" / "candidate_december.png", f"The exact chart from score.py: Lexington to Fort Wayne, {dist} mi, Dry Van, {wt} lb; predicted rates run from ${lo_} to ${hi_}, a weekly cycle of about ${cyc}.", ["b9"], w=7.0),
          PR(f"<b>What it is.</b> The chart is the one the provided score.py draws from the {D('n_dec')} fixed input rows. I fit the shipped model once on all {D('n_train', ',.0f')} labelled rows and predict those rows through the same code path as the validation rows.", ["b9"]),
          PR(f"<b>The assumption.</b> The December level is the training level at the end of {D('train_last')} (persistence), plus the weekday cycle, with no holiday effect. Holiday effects cannot be learned from January to October data.", ["b9", "E19"]),
          PR(f"<b>The band.</b> Past two-month persistence errors had an RMS of {EV('E19', f='.2f')}%, about ${band} on this line. That is a historical error, not a forecast interval, and no label after {D('train_last')} exists to check the level.", ["E19", "E20"]),
          SOEV("<b>So what.</b> The weekly shape is well supported; the absolute level is the model's largest unvalidated risk (section 8).", ["b9", "E19", "E20"], ["E19"])]
    return S

# ---------------------------------------------------------------- section 8: limits
def mp_limits(pg):
    shifts = [float(r["level_error_pct"]) for r in table("p3c_c4_edge_over_b3") if r["scope"] == "common" and r["labels"] == "all rows"]
    ur = float(row("p3b_a6_validation_rows_affected", lam="0.5", equipment="both")["rows_affected"])
    S = [PageBreak()] + SECTION(pg, "sec8", 0)
    S += [PR(f"<b>The November-December level is unvalidated.</b> No labels exist after {D('train_last')}, and past two-month persistence errors had an RMS of {EV('E19', f='.2f')}%. Candidate-v3 still beats B3 at every imposed level shift from {X(min(shifts), '+.0f', 'min imposed level shift in p3c_c4_edge_over_b3', 'reports/tables/p3c_c4_edge_over_b3.csv')}% to {X(max(shifts), '+.0f', 'max imposed level shift in p3c_c4_edge_over_b3', 'reports/tables/p3c_c4_edge_over_b3.csv')}%, but nothing checks the real level.", ["E19", "E20"]),
          PR(f"<b>The quarter-end term is post-hoc.</b> I picked the three quarter-ends after looking at the data (p = {T('p3b_a6_selection_adjusted_p', 'p', '.4f', reading='observed (triple fixed in advance): rank 1 of 120')} unadjusted, {T('p3b_a6_selection_adjusted_p', 'p', '.3f', reading='selected among the 20 equally spaced triples: 20/120')} adjusted for the selection). So I apply it at half strength, to {X(ur, ',.0f', 'rows affected at lambda 0.5 (both equipment)', 'reports/tables/p3b_a6_validation_rows_affected.csv')} validation rows.", ["E18"]),
          PR(f"<b>K5's gain depends on one design choice.</b> With the weighted residual centring the code uses, K5 changes MAE by {SV('E21', 'shipped', f='+.2f')}; with unweighted centring the change is {SV('E21', 'rcentre_unweighted', f='+.2f')}, which is below the margin I set in advance.", ["E21"]),
          PR("<b>R1-R6 are development folds.</b> I chose the structure while looking at the same six origins and screened many challengers, so selection effects remain. A winner's-curse check exists, but R1-R6 is not a held-out test.", ["b3"]),
          PR(f"<b>The blind rebuild covered part of the model.</b> I rebuilt candidate-final and C3b blind from the written specification, checked with leakage canaries and deliberately injected bugs; both matched exactly, and K5 matched within tolerance (largest difference ${AUD(('layer_exactness', 'K5_vs_outputs_candidate_v3_max_abs_usd'), '.2f')}). The bootstrap and Holm adjudication, the new-city holdout, the R1-R3 check and the scale sweep were not re-run.", ["E22"]),
          PR("<b>The hidden metric is unknown.</b> I optimise MAE and guard MedAPE and RMSE, but RMSE is dominated by the outlier rows and differs little between models.", ["b10"]), EVID(["E18", "E19", "E20", "E21", "E22", "b10"])]
    return S

# ---------------------------------------------------------------- section 9: reproduction
def mp_repro(pg):
    env_max = X(max(max(float(r['val_max_abs_diff']), float(r['dec_max_abs_diff'])) for r in table('p3k_environment_check')), '.2f', 'max abs difference of the validation and December predictions over the environments of p3k_environment_check', 'reports/tables/p3k_environment_check.csv')
    code = ["sh scripts/setup_data.sh &lt;dir&gt; &amp;&amp; sh scripts/predict.sh &amp;&amp; sh scripts/verify_outputs.sh", "python3 -m venv .venv &amp;&amp; .venv/bin/pip install -r requirements.txt",
            f"tested: Python 3.14; 3.9, 3.10, 3.11 with requirements-compat.txt; max diff ${env_max}", f"sha256  {SHA('candidate_v3/validation_predictions.csv')}"]
    ct = Table([[Paragraph(c, CODE9)] for c in code], colWidths=[7.2 * inch]); ct.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f1f1ee")), ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#8c8c88")), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    cm = [["file", "role"], ["scripts/predict.sh", "runs the shipped model and score.py"], ["scripts/verify_outputs.sh", "schema, IDs, hashes of the outputs"], ["src/p3c_final_v3.py", "final fit and predictions (V3Model)"],
          ["src/p3b_models.py, src/p3c_models.py", "city and lane shrinkage, outlier weights; boosted residual layer"], ["src/harness.py, src/split.py, src/stats.py", "rolling origins, city holdout, paired bootstrap"],
          ["src/clean.py, src/features.py", "cleaning and features"], ["scripts/build_report.py, scripts/check_report.py", "this report and its checks"]]
    S = SECTION(pg, "sec9", 3.4)
    S += [CL_("9. Reproduction " + " ".join(code), ["b11"]), KeepTogether([Tally("box", " ".join(code)), ct]), Spacer(1, 5), P("Code map", MH2), MT(cm, [3.0 * inch, 4.2 * inch], space=3),
          PR(f"The full notes, with the code map in prose, are in {REF('b11')}. Outputs are deterministic and byte-identical across the recorded comparisons.", ["b11"]), EVID(["b11"])]
    return S
def CL_(t, refs): CLD(t, refs); return Spacer(1, 0)

def main_pages(pg, final=None):
    CUR["pg"] = pg; WORDS.clear(); CLAIMS.clear(); S = []
    S += mp1(pg) + [PageBreak()] + mp2(pg)
    for f in (mp_data, mp_quality, mp_valid, mp_model, mp_results, mp_dec, mp_limits, mp_repro): S += f(pg)
    return S

# ------------------------------------------------------------------ appendix
PANEL_ORDER = [r["id"] for r in table("p3f_evidence")]
def appendix(pg):
    S = [Anchor("appC", pg, ("Appendix C. Evidence appendix: one proof panel per finding", 0)), P("Appendix C. Evidence appendix: one proof panel per finding", H1),
         P("Each panel: the claim, the test design in two lines, a figure, the numbers with 95% intervals where they exist, the rule, the verdict. Where a proof does not fully exist, the panel says so. Sources are in reports/tables/p3f_evidence.csv (one row per panel: source_table, source_key).", SM)]
    for i in PANEL_ORDER:
        if i != "E23": S.append(panel(i, pg))
    S += d_panels(pg)
    S.append(where_panel(pg))
    S.append(Anchor("end", pg)); return S

def build(out, pg, final):
    doc = BaseDocTemplate(str(out), pagesize=letter, leftMargin=0.65 * inch, rightMargin=0.65 * inch, topMargin=0.55 * inch, bottomMargin=0.6 * inch, title="Freight rate prediction: validation approach, model and evidence", author="", subject="candidate-v3", invariant=1)
    fr = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="f", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    doc.addPageTemplates([PageTemplate(id="p", frames=[fr], onPage=Foot("Freight rate prediction: validation approach, model and evidence", pg))])
    blocks = [what_data_shows(pg), app_quality(pg), app_validation(pg), app_model(pg), app_results(pg), app_summary(pg), app_december(pg), app_risks(pg), app_repro(pg)]
    appB = [Anchor("appB", pg, ("Appendix B. Moved tables and full text", 0)), P("Appendix B. Moved tables and full text", H1),
            P("Everything the main body summarises, in full and unchanged in content: B1 data findings (7), B2 quality issues (7), B3 validation rules 4.1 to 4.7, B4 component table, B5 results tables including per-origin rows, B6 standard metrics, B7 where the model does badly, then the full summary (B8), December chart method (B9), limits (B10) and the reproduction notes with the code map (B11).", SM)]
    for b in blocks: appB += [CondPageBreak(1.8 * inch)] + b
    story = main_pages(pg, final) + [PageBreak()] + index_block(pg) + [PageBreak()] + appB + [PageBreak()] + appendix(pg)
    doc.build(story)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(ROOT / "report.pdf")); a = ap.parse_args()
    architecture(PF / "architecture.png")
    fig, ax = plt.subplots(figsize=(7.2, 2.0)); xs = np.arange(6); w = 0.26
    for j, (m, c) in enumerate((("B3", C1), ("candidate-final", "#6b9fb5"), ("candidate-v3", C0))):
        v = [cell("p3f_headline_scores", f"R{k + 1}_MAE", model=m) for k in range(6)]; ax.bar(xs + (j - 1) * w, v, w, color=c, label=m)
    ax.set_xticks(xs); ax.set_xticklabels([f"R{k + 1}  (origin {D('R' + str(k + 1) + '_origin')[5:]})" for k in range(6)], fontsize=6.5); ax.set_ylabel("MAE ($)"); ax.legend(frameon=False, fontsize=6.5, ncol=3, loc="upper right"); ax.set_title("Forward MAE at each rolling origin (identical test rows)", fontsize=8); _clean(ax); fig.tight_layout(pad=0.3); fig.savefig(PF / "headline.png", dpi=200); plt.close(fig)
    pg = {}; tmp = Path(a.out).with_suffix(".pass1.pdf"); build(tmp, pg, False)          # pass 1 collects the page of every anchor
    USED.clear(); pg2 = dict(pg); build(Path(a.out), pg2, True)                            # pass 2 prints the page numbers in the index
    if pg2 != pg:
        USED.clear(); pg3 = dict(pg2); build(Path(a.out), pg3, True); pg2 = pg3
    tmp.unlink(missing_ok=True)
    nmain = pg2["appendix"] - 1; total = pg2["end"]
    ks = [pg2[f"sec{k}"] for k in range(1, 10)]; assert nmain <= (99 if os.environ.get('REPORT_DEV') else 12) and ks == sorted(ks) and ks[0] == 1, f"main body must be at most twelve pages with sections in order: {pg2}"
    json.dump(dict(pages=pg2, main_body_pages=nmain, appendix_pages=total - nmain, total_pages=total), open(TAB / "p3f_report_pages.json", "w"), indent=1)
    with open(TAB / "p3f_numbers_manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["text", "key", "source", "locator", "formula"]); w.writeheader(); [w.writerow(v) for v in sorted(USED.values(), key=lambda r: (r["source"], r["key"]))]
    with open(TAB / "p3l_figure_numbers.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["text", "source"]); [w.writerow([k, v]) for k, v in sorted(FUSED.items())]
    with open(TAB / "p3l_word_counts.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["page", "running_words", "caption_words", "box_words"]); [w.writerow([k, v["running"], v["caption"], v["box"]]) for k, v in sorted(WORDS.items())]
    with open(TAB / "p3l_claim_map.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["page", "text", "refs", "has_number"]); w.writeheader(); [w.writerow(c) for c in CLAIMS]
    print(f"report written: main body {nmain} pages, appendix {total - nmain} pages, {len(USED)} registered numbers, {len(FUSED)} figure numbers")
