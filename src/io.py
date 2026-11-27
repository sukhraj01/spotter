"""Loaders. Always read from the copies in data/; never mutate and never write to raw."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SEED = 42


def load_train(path=None) -> pd.DataFrame:
    df = pd.read_csv(path or DATA / "train_test.csv", parse_dates=["date"])
    return df


def load_validation(path=None) -> pd.DataFrame:
    return pd.read_csv(path or DATA / "validation.csv", parse_dates=["date"])


def load_template(path=None) -> pd.DataFrame:
    return pd.read_csv(path or DATA / "validation_predictions_template.csv")


def load_december(path=None) -> pd.DataFrame:
    return pd.read_csv(path or DATA / "december_chart_inputs.csv", parse_dates=["date"])
