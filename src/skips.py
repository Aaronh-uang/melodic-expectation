"""von Hippel & Huron (2000), Study 1: classify skips relative to the median pitch.

A skip is an interval larger than `threshold` semitones (they used 2).
Each skip is classified by where it starts and lands relative to the melody's
median pitch, then we record whether the NEXT interval reverses direction or
continues in the same direction.

    departing    moves away from the median without crossing it
    crossing     crosses from one side of the median to the other
    landing      lands exactly on the median
    approaching  moves toward the median without reaching it

Post-skip reversal predicts reversals after all four types.
Regression to the mean predicts: reverse, reverse, 50/50, continue.
"""

import statistics
from collections import Counter

SKIP_TYPES = ["departing", "crossing", "landing", "approaching"]


def classify_skip(start, end, median):
    """Return the skip type for a move from `start` to `end` (MIDI numbers)."""
    up = end > start
    # Mirror downward skips so the same rules apply.
    s, e, m = (start, end, median) if up else (-start, -end, -median)
    if e == m:
        return "landing"
    if s < m < e:
        return "crossing"
    if e < m:
        return "approaching"
    return "departing"  # s >= m and e > m


def skip_successors(melody, threshold=2):
    """Yield (skip_type, outcome) for every skip in one melody.

    outcome is "reverse" or "continue". A repeated note after the skip has no
    direction, so it is skipped. Intervals never cross a rest.
    """
    median = statistics.median(melody["pitches"])
    for seg in melody["segments"]:
        for a, b, c in zip(seg, seg[1:], seg[2:]):
            first, second = b - a, c - b
            if abs(first) <= threshold or second == 0:
                continue
            outcome = "reverse" if (first > 0) != (second > 0) else "continue"
            yield classify_skip(a, b, median), outcome


def tally(melodies, threshold=2):
    """Count reversals and continuations per skip type across melodies."""
    counts = Counter()
    for mel in melodies:
        for kind, outcome in skip_successors(mel, threshold):
            counts[(kind, outcome)] += 1
    return counts


def tally_table(counts):
    """Rows of (type, reversals, continuations, % reversal) in a fixed order."""
    rows = []
    for kind in SKIP_TYPES:
        r, c = counts[(kind, "reverse")], counts[(kind, "continue")]
        pct = 100 * r / (r + c) if (r + c) else float("nan")
        rows.append((kind, r, c, pct))
    return rows


def model_skip_test(models, melodies, threshold=2):
    """Compare what each model EXPECTS after a skip with what the melody DOES.

    For every skip followed by a non-repeated note, records:
      melody id, skip type, actual outcome (1 = reversed), and for each model
      its expected share of reversal (probability on reversing / on moving).
    Returns a list of dicts (one per skip), ready for pandas.
    """
    import numpy as np
    from markov import iter_events, expected_reversal

    rows = []
    for mel in melodies:
        median = statistics.median(mel["pitches"])
        current = [p for seg in mel["segments"] for p in seg[:-1]]   # note each event starts on
        for (prev, pos, nxt), p in zip(iter_events(mel), current):
            if not prev or abs(prev[-1]) <= threshold or nxt == 0:
                continue
            last = prev[-1]
            row = {"melody": mel["id"],
                   "skip_type": classify_skip(p - last, p, median),
                   "actual_reversal": float(np.sign(nxt) != np.sign(last))}
            for name, model in models.items():
                row[name] = expected_reversal(model, prev, pos)
            rows.append(row)
    return rows
