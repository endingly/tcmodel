"""Stage O. Compare direct S3 and overlapped S4 completion at a common 87-bit feedback bank."""

from dataclasses import replace

from generate import build
from lane_p import Tuning
from study_n import CASES as BASES
from study_p import WINNER, measure_tuned, scan

CASES = {
    "m_direct": (*BASES["h31_l32"], Tuning()),
    "n_overlap": (*BASES["neg16_8"], Tuning()),
}
for rep in (8, 10):
    design, local = BASES[f"neg16_{rep}"]
    CASES[f"p_direct{rep}"] = (design, replace(local, csa_cut=13, split=False), WINNER)
    CASES[f"p_overlap{rep}"] = (design, local, WINNER)


for rep in (8, 10, 12):
    design, local = BASES["neg16_8"]
    CASES[f"p_rows{rep}"] = (
        design,
        replace(local, replicate=rep, split=False),
        replace(WINNER, drive_sum=False),
    )


def sample(task):
    design, local, tuning = CASES[task[0]]
    code = build(design, local, feedback=True)
    return measure_tuned(
        task, code, tuning, (0, 8, 13, 22, 30, 31), bench="check_o.cpp", input_mask_bits=8
    )


if __name__ == "__main__":
    scan(CASES, sample)
