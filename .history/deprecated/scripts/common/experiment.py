"""模型源码指纹和实验文件读写。"""
import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def fingerprint(*extra):
    """记录实际建模源码及实验脚本指纹，而非仅记录可能未提交的 HEAD。"""
    paths = sorted([*ROOT.glob('model/**/*.cpp'), *ROOT.glob('model/**/*.hpp'),
                    ROOT/'CMakeLists.txt', ROOT/'model/cmodel/CMakeLists.txt',
                    *extra])
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(key for r in rows for key in r)),
                           lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
