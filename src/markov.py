"""Two variable-order Markov models of melodic expectation.

Both predict the NEXT melodic interval (in semitones), which fixes the next
pitch. They differ only in what they are allowed to know:

  IntervalModel(use_position=False)  the "interval-only" model
      context = the previous k intervals. It knows how the melody has been
      moving, but not where it sits in its range.

  IntervalModel(use_position=True)   the "range-aware" (pitch-based) model
      context = the previous k intervals PLUS the current note's position in
      the melody's range: its distance in semitones from the mean of all the
      pitches heard so far (a running estimate of the tessitura's centre).

Smoothing follows the spirit of Pearce & Wiggins (2006): predictions from all
context lengths are blended, with longer contexts trusted more when they have
been seen often (Witten-Bell interpolation). Unseen intervals never get zero
probability.

Surprise for an event is its information content, -log2 P(event), in bits.
"""

import math
from collections import Counter, defaultdict

import numpy as np

MAX_IV = 24                      # intervals are clipped to +/- two octaves
ALPHABET = list(range(-MAX_IV, MAX_IV + 1))
IDX = {iv: i for i, iv in enumerate(ALPHABET)}
POS_CLIP = 7                     # range position clipped to +/- 7 semitones


def clip_iv(iv):
    return max(-MAX_IV, min(MAX_IV, iv))


def iter_events(melody):
    """Yield (previous_intervals, position, next_interval) for one melody.

    previous_intervals: intervals so far in the current segment (never across a rest)
    position: current pitch minus the running mean of all pitches so far, rounded
    """
    heard = []
    for seg in melody["segments"]:
        prev = []
        for i, p in enumerate(seg):
            heard.append(p)
            if i + 1 < len(seg):
                mean = sum(heard) / len(heard)
                pos = max(-POS_CLIP, min(POS_CLIP, round(p - mean)))
                nxt = clip_iv(seg[i + 1] - p)
                yield tuple(prev), pos, nxt
                prev.append(clip_iv(seg[i + 1] - p))


class IntervalModel:
    def __init__(self, order=2, use_position=False):
        self.order = order
        self.use_position = use_position
        self.counts = defaultdict(Counter)   # context key -> Counter of next intervals
        self.name = ("range-aware" if use_position else "interval-only") + f" (order {order})"

    # ---- context keys, longest first -------------------------------------------------
    def _keys(self, prev, pos):
        k = min(self.order, len(prev))
        ctx = [tuple(prev[len(prev) - j:]) if j else () for j in range(k, -1, -1)]
        if self.use_position:
            return [("pos", pos, c) for c in ctx] + [("all",)]
        return [("iv", c) for c in ctx]

    def fit(self, melodies):
        for mel in melodies:
            for prev, pos, nxt in iter_events(mel):
                for key in self._keys(prev, pos):
                    self.counts[key][nxt] += 1
        return self

    def distribution(self, prev, pos):
        """Probability of each interval in ALPHABET as the next interval."""
        p = np.full(len(ALPHABET), 1.0 / len(ALPHABET))      # uniform base
        for key in reversed(self._keys(prev, pos)):           # shortest -> longest
            seen = self.counts.get(key)
            if not seen:
                continue
            total, types = sum(seen.values()), len(seen)
            ml = np.zeros(len(ALPHABET))
            for iv, c in seen.items():
                ml[IDX[iv]] = c
            p = (ml + types * p) / (total + types)            # Witten-Bell blend
        return p

    def surprise(self, melodies):
        """Information content (bits) of every interval in the given melodies."""
        out = []
        for mel in melodies:
            for prev, pos, nxt in iter_events(mel):
                out.append(-math.log2(self.distribution(prev, pos)[IDX[nxt]]))
        return np.array(out)


def expected_reversal(model, prev, pos):
    """Share of the model's probability on reversing vs. continuing after the
    last interval in `prev` (repeated notes excluded, as in the corpus test)."""
    p = model.distribution(prev, pos)
    last = prev[-1]
    ivs = np.array(ALPHABET)
    rev = p[(ivs != 0) & (np.sign(ivs) != np.sign(last))].sum()
    cont = p[(ivs != 0) & (np.sign(ivs) == np.sign(last))].sum()
    return rev / (rev + cont)


def generate(model, start_pitch, length, rng, low=36, high=96):
    """Sample a melody of `length` notes from a model, one interval at a time.

    The model sees exactly the context it was trained on (previous intervals and,
    for the range-aware model, the position relative to the running mean).
    Pitches are kept inside MIDI 36-96 (C2-C7) only to stop numerical blow-ups;
    melodies that would leave that band are resampled at that step.
    """
    pitches, prev = [start_pitch], []
    while len(pitches) < length:
        p = pitches[-1]
        mean = sum(pitches) / len(pitches)
        pos = max(-POS_CLIP, min(POS_CLIP, round(p - mean)))
        dist = model.distribution(tuple(prev[-model.order:]) if prev else (), pos)
        for _ in range(20):
            iv = ALPHABET[rng.choice(len(ALPHABET), p=dist)]
            if low <= p + iv <= high:
                break
        pitches.append(p + iv)
        prev.append(iv)
    return pitches
