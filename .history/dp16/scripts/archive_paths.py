"""Resolve archived drivers and shared project helpers independently of the caller's cwd."""
import sys
from pathlib import Path

ARCHIVE = Path(__file__).resolve().parents[1]
SHARED = ARCHIVE.parent / 'deprecated/scripts'
sys.path.insert(1, str(SHARED))

from common.experiment import ROOT, fingerprint as model_fingerprint, sha, write_csv


def script(name):
    candidate = ARCHIVE / 'scripts' / name
    return candidate if candidate.is_file() else SHARED / name


def fingerprint(*sources):
    # Preserve the original .history/dp16 paths through the snapshot's relative link.
    def in_snapshot(path):
        if path.is_relative_to(ARCHIVE):
            return ROOT / '.history/dp16' / path.relative_to(ARCHIVE)
        return path

    files = (Path(__file__).resolve(), ARCHIVE / 'model/cmodel/src/dp_k16.cpp',
             ARCHIVE / 'model/cmodel/tests.cmake', *sources)
    return model_fingerprint(*(in_snapshot(path) for path in files))
