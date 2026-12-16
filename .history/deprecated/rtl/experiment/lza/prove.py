"""Exhaustion of all 2^170 pairs by merging equivalent low-bit prefixes."""
from collections import Counter
import csv
import sys

# State after column i-1: carry, carry of ~sum+1, previous OR and AND,
# highest markers for both candidates, highest bits of sum and ~sum+1.
# -1 means there has been no one. Weights count the ordered (x, y) pairs.
states = {(0, 1, 0, 0, -1, -1, -1, -1): 1}
for i in range(85):
    new = Counter()
    for (carry, inc, either, both, pos, neg, top, inv), count in states.items():
        for x, y, weight in ((0, 0, 1), (0, 1, 2), (1, 1, 1)):
            s = x + y + carry
            mag = (1 - (s & 1)) + inc
            p = x ^ y
            next_state = (s >> 1, mag >> 1, x | y, x & y,
                          i if p ^ either else pos, i if (1 ^ p ^ both) else neg,
                          i if s & 1 else top, i if mag & 1 else inv)
            new[next_state] += weight * count
    states = new
    assert sum(states.values()) == 1 << (2 * i + 2)

hist = Counter()
for (_, _, _, _, pos, neg, top, inv), count in states.items():
    if top < 0:
        assert pos == -1
        hist['zero', 0] += count
        continue
    negative = top == 84
    real = inv if negative else top
    predict = max(0, neg if negative else pos)
    correction = real - predict
    assert -1 <= correction <= int(negative), (negative, predict, real)
    hist['negative' if negative else 'positive', correction] += count
assert hist['zero', 0] == 1 << 85
assert sum(hist.values()) == 1 << 170
writer = csv.writer(sys.stdout, lineterminator='\n')
writer.writerow(['sign', 'correction', 'pairs'])
for key, count in sorted(hist.items()):
    writer.writerow([*key, count])
