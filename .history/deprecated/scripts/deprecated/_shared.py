"""历史入口从任意工作目录运行时，共用上层 scripts/common。"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from common import accuracy
from common.experiment import ROOT, fingerprint as model_fingerprint, sha, write_csv
from common.measurement import MIXED, RANDOM, SEEDS, STANDARD, measure, run


def fingerprint():
    return model_fingerprint(Path(__file__).resolve(), HERE/'study_fp16_phase1.py',
                             *sorted((HERE.parent/'common').glob('*.py')))
