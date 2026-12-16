"""检查时序文档的模块覆盖、相对链接及可执行基线示例。"""
import csv
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def main(executable):
    """文档中的单元素时间表必须与实际握手拍号一致。"""
    root = Path(__file__).resolve().parents[3]
    document = root/'docs/cmodel_timing.md'
    text = document.read_text()
    links = re.findall(r'\[[^\]]+\]\(([^)]+)\)', text)
    for link in links:
        if link.startswith(('https://', 'http://', '#')): continue
        assert (document.parent/link.split('#')[0]).resolve().is_file(), link
    include_dir = root/'model/cmodel/include'
    for header in include_dir.rglob('*.hpp'):
        if re.search(r'class\s+\w+\s*:\s*public\s+sc_core::sc_module', header.read_text()):
            assert any(link.endswith('/'+header.relative_to(include_dir).as_posix()) for link in links), header
    example = re.search(r'accepted=(\d+), first_issue=(\d+), compute_done=(\d+), retired=(\d+)', text)
    assert example, '缺少可核验的基线拍号'
    with tempfile.TemporaryDirectory(prefix='mma-timing-doc-') as directory:
        timings = Path(directory)/'timings.csv'
        subprocess.run([executable, '--m', '1', '--n', '1', '--k', '1', '--requests', '1',
                        '--timings', str(timings)], check=True, capture_output=True, text=True)
        row = next(csv.DictReader(timings.open()))
        actual = tuple(int(row[k]) for k in ['accepted', 'first_issue', 'compute_done', 'retired'])
        assert actual == tuple(map(int, example.groups())), (actual, example.groups())
    print('时序文档覆盖全部模块，链接和基线逐拍示例核验通过')

if __name__ == '__main__': main(sys.argv[1])
