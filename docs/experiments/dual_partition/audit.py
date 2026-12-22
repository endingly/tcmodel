"""Replay the independent M32 C-prefetch sweep with the original SystemC bench."""
import argparse
import csv
import io
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]
SUITE = """
void suite(Bench& b) {
  for (unsigned n : {8u, 16u, 24u, 32u})
    for (unsigned k = 16; k <= 128; k += 16) {
      auto r = make_request(32, n, k, true);
      for (bool peer : {false, true})
        for (unsigned pressure : {0u, 1u}) {
          constexpr auto preload = PartitionOverlap::ab_c;
          b.run("ab", r, {}, 0, peer, pressure);
          b.run("ab_c", r, {.overlap = preload}, 0, peer, pressure);
          b.run("ab_c_copy", r, {.overlap = preload, .copy_a = true}, 0, peer, pressure);
          b.run("ab_c_lock", r, {.overlap = preload, .lockstep = true}, 0, peer, pressure);
          b.run("ab_c16", r, {.overlap = preload, .c_depth = 16}, 0, peer, pressure);
        }
    }
}
}
"""


def run(build, prefix, compiler):
    # Keep the public driver and CSV header intact. Replace its suite in a temporary TU.
    source = (ROOT / "model/cmodel/examples/partition_study.cpp").read_text()
    begin = source.index("void suite(Bench& b)")
    end = source.index("int sc_main(", begin)
    with tempfile.TemporaryDirectory() as tmp:
        cpp, exe = Path(tmp) / "audit.cpp", Path(tmp) / "audit"
        cpp.write_text(source[:begin] + SUITE + source[end:])
        subprocess.run([
            compiler, "-std=c++20", "-O2", cpp,
            "-I", ROOT / "model/cmodel/examples",
            "-I", build / "include/cmodel/0", "-I", build / "include/fmodel/0",
            "-isystem", prefix / "include", build / "model/cmodel/libtcmodel_cmodel.a",
            build / "libtcmodel_fmodel.a", prefix / "lib/libsystemc.a", "-o", exe,
        ], check=True)
        return subprocess.check_output([exe, "2"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="Release build directory with static tcmodel libraries")
    parser.add_argument("systemc_prefix", type=Path, help="C++20 SystemC installation with lib/libsystemc.a")
    parser.add_argument("--compiler", default="c++")
    parser.add_argument("--output", type=Path, help="write the new CSV here before comparison")
    args = parser.parse_args()
    data = run(args.build, args.systemc_prefix, args.compiler)
    if args.output:
        args.output.write_bytes(data)
    records = list(csv.DictReader(io.StringIO(data.decode())))
    if len(records) != 640 or data != Path(__file__).with_suffix(".csv").read_bytes():
        raise SystemExit("Audit output differs from the archived 640 cases")
    for x, y in [(0, 1), (1, 2), (1, 3), (1, 4)]:
        delta = [int(b["ack"]) - int(a["ack"]) for a, b in zip(records[x::5], records[y::5])]
        print(records[y]["case"], "vs", records[x]["case"],
              "faster", sum(d < 0 for d in delta), "same", delta.count(0),
              "slower", sum(d > 0 for d in delta))


if __name__ == "__main__":
    main()
