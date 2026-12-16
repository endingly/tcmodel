"""Fixed-latency broadcast with independent or grouped issue and phase scheduling."""
from study_ab_issue import replay, sweep

MODES = ("reserved", "credit_minus1", "reserved8", "reserved_global")


if __name__ == "__main__":
    sweep(MODES, replay, "ab_reserved", __file__)
