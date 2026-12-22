"""Enumerate an eight-pipeline mapping. These are traffic bounds, not a cycle model."""
import argparse
import csv
from pathlib import Path


def batches(first_lane, col, width, swap):
    """One 16 x width tile. Second path may exchange adjacent column pairs."""
    groups, seen = [], set()
    for row in range(first_lane, first_lane + 16, 4):
        for pair in range(width // 2):
            start = col + 2 * (pair ^ int(swap))
            words = {(i, j) for i in range(row, row + 4) for j in (start, start + 1)}
            banks = {(i ^ (j << 2)) % 32 for i, j in words}
            assert len(banks) == 8 and not seen.intersection(words)
            seen.update(words)
            groups.append(banks)
    assert len(seen) == 16 * width
    return groups


def source_groups(starts, rotate):
    """Each aligned 32-byte source line hits one of four disjoint bank groups."""
    beats = clashes = 0
    seen = set()
    for t in range(16):
        banks = []
        for group, (base, length) in enumerate(starts):
            if t >= length:
                continue
            offset = t if not rotate else (t // 4) * 4 + (t + group) % 4
            line = base + offset
            assert offset < length and line not in seen
            seen.add(line)
            banks.append(line % 4)
        beats += bool(banks)
        clashes += len(set(banks)) < len(banks)
    assert len(seen) == sum(length for _, length in starts)
    return beats, clashes


def mapping(m, n):
    # Four partitions on M, two pipelines on N. No reuse between successive waves.
    independent = shared = busy = local_fill = same = swapped = skewed = overlap = 0
    beats = natural = rotated = 0
    for row in range(0, m // 4, 16):
        for col in range(0, n, 32):
            width = min(32, n - col)
            left, right = min(width, 16), max(0, width - 16)
            sources_a = [(p * (m // 4) + row, 16) for p in range(4)]
            sources_b = [(m + col, left), (m + col + 16, right)]
            for sources in (sources_b, sources_a):
                active, conflicts = source_groups(sources, False)
                beats += active
                natural += conflicts
                rotated += source_groups(sources, True)[1]
            independent += 4 * (16 * (1 + bool(right)) + width) * 32
            shared += (4 * 16 + width) * 32
            # Synchronized wave. Each local input accepts one 32-byte vector/cycle.
            busy += 2 * left
            local_fill += max(2 * left, 16 + left)
            a = batches(row, col, left, False)
            b = batches(row, col + 16, right, False)
            c = batches(row, col + 16, right, True)
            # Per partition, one direction only. Count simultaneous address pairs,
            # not delays; actual arbitration may move a request to a later cycle.
            overlap += len(b)
            same += sum(bool(x & y) for x, y in zip(a, b))
            swapped += sum(bool(x & y) for x, y in zip(a, c))
            skewed += sum(bool(x & y) for x, y in zip(a[1:], c))
    work = m * n // 64
    assert shared % 128 == 0 and work <= busy <= local_fill
    assert not rotated and beats == local_fill
    return dict(m=m, n=n, ideal_cycles=work, synchronized_cycles=busy,
                local_fill_bound=local_fill, independent_B=independent,
                multicast_B=shared, source_bound=shared // 128,
                ingress_bound=(shared + (m + n) * 32) // 128,
                smem_beats=beats, smem_conflicts=natural, smem_rotated_conflicts=rotated,
                overlap_per_partition=overlap, same_conflicts=same,
                swapped_conflicts=swapped, swapped_late_conflicts=skewed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = [mapping(m, n) for m in (64, 128) for n in range(8, 257, 8)]
    wide = rows[-1]
    assert (wide["ideal_cycles"], wide["independent_B"], wide["multicast_B"],
            wide["source_bound"], wide["ingress_bound"]) == (512, 131072, 49152, 384, 480)
    assert wide["same_conflicts"] == 512 and not wide["swapped_conflicts"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
