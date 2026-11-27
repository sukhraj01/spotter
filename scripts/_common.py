import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.io import *; from src.clean import *; from src.split import *
from src.baselines import *; from src.metrics import *
TAB = ROOT / "reports" / "tables"; FIG = ROOT / "reports" / "figures"
TAB.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)

def get_data():
    return clean(load_train()), clean(load_validation())

def md(df, floatfmt=".3f"):
    return df.to_markdown(index=False, floatfmt=floatfmt)

def save(df, name):
    df.to_csv(TAB / f"{name}.csv", index=False)
    (TAB / f"{name}.md").write_text(md(df))
    print(f"\n### {name}\n" + md(df))
