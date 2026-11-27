"""Phase 3B shared helpers (builds on _p2common)."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".pkgs"))
from _p2common import *
from src.final_model import build_spec, load_config, region_recipes, december_frame, train_and_predict, ORIGIN
from src.p3b_models import *
from src.p3b_run import run, full_fit
from src.p3b_common import *

CFG = load_config(); RECIPES = region_recipes(CFG)
def final(): return load_result("P2C_BASE")
