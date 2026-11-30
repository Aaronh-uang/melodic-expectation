"""von Hippel (2002): do listeners predict melodic direction from the last
interval (skip reversal) or from pitch height (regression to the mean)?

Experiment (his section 2): each trial is a 12-note melody made of a random
ordering of the 12 pitch classes, in steady quarter notes, mean pitch fixed
halfway between D4 and E-flat4 (MIDI 62.5), squeezed into the narrowest range
the constraints allow. Two variables are crossed:
    last interval: -11 ... -1 and +1 ... +11 semitones (22 levels)
    height of the last note: -4.5 ... +4.5 semitones from the mean (10 levels)
Listeners answered: will the melody continue up or down?

MUSICIANS_* are the averages for 28 music students, read off his Figure 1
(dot centres measured from the page image; accurate to about +/-1 point).
"""

import itertools

import numpy as np

MEAN_PITCH = 62.5
HEIGHTS = [-4.5, -3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 4.5]
INTERVALS = [i for i in range(-11, 12) if i != 0]

# % of trials on which musicians predicted an UPWARD continuation
MUSICIANS_BY_HEIGHT = dict(zip(HEIGHTS, [54.1, 51.8, 50.1, 50.1, 48.7, 49.0, 48.7, 49.6, 44.0, 48.0]))
MUSICIANS_BY_INTERVAL = dict(zip(INTERVALS, [
    69.3, 69.6, 69.9, 63.9, 66.4, 62.4, 55.1, 62.8, 53.7, 42.0, 33.6,      # -11 ... -1
    58.8, 63.9, 40.4, 39.9, 31.7, 35.7, 34.9, 32.2, 30.1, 27.5, 36.8]))    # +1 ... +11


def make_stimulus(interval, height, rng):
    """One 12-note trial melody following von Hippel's (2002) constraints."""
    last = int(MEAN_PITCH + height)
    penult = last - interval
    used = {last % 12, penult % 12}
    others = [c for c in rng.permutation(12) if c not in used]          # 10 pitch classes, random order
    # the two placements of each pitch class nearest the target mean
    options = []
    for c in others:
        cands = sorted(range(c + 36, c + 96, 12), key=lambda p: abs(p - MEAN_PITCH))[:2]
        options.append(cands)
    best, best_key = None, None
    for combo in itertools.product(*options):
        notes = list(combo) + [penult, last]
        key = (round(abs(np.mean(notes) - MEAN_PITCH), 6), max(notes) - min(notes))
        if best_key is None or key < best_key:
            best, best_key = notes, key
    return best


def p_up(model, notes, pos_clip=7):
    """Model's probability that the next note goes UP (repeated note excluded)."""
    from markov import ALPHABET
    ivs = [b - a for a, b in zip(notes, notes[1:])]
    pos = max(-pos_clip, min(pos_clip, round(notes[-1] - np.mean(notes))))
    dist = model.distribution(tuple(ivs[-model.order:]), pos)
    a = np.array(ALPHABET)
    up, down = dist[a > 0].sum(), dist[a < 0].sum()
    return up / (up + down)
