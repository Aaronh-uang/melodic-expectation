"""Listener data from Schellenberg (1996), Experiment 1.

Twenty listeners heard 8 fragments of British folk songs (his Figure 3) and
rated how well each of 15 diatonic test tones continued the fragment, on a
1-7 scale. The averaged ratings are his Appendix A. Pearce & Wiggins (2006,
Experiment 2) used the same data to test their statistical model.

Fragments 1-4 end on a small interval (2 or 3 semitones); fragments 5-8 end on
a large interval (9 or 10 semitones), i.e. a skip.

Transcription notes: pitches were transcribed by hand from Figure 3
(Cognition 58, p. 84). Tied notes are merged and rests are ignored, so each
fragment is one continuous context. Each fragment's last note is the middle
(8th) of its 15 test tones in Appendix A, which checks the transcription.
"""

from music21 import pitch as m21pitch

# Pitches as note names, transcribed from Schellenberg (1996), Figure 3.
FRAGMENT_NOTES = {
    1: "D4 E4 F#4 F#4 E4 E4 D4 A4 D5 D5 C#5 B4 A4 A4 A4 D5 A4 A4 G4",
    2: "F4 E-4 D-4 B-3 B-3 F4 E-4 D-4 C4 C4 B-3 F4 B-4 B-4 B-4 C5",
    3: "B4 A4 G4 G4 G4 E4 E4 D4 D4 D5 D5 B4 D5 E5 D5 B4",
    4: "A4 F4 E4 D4 A4 D5 A4 G4 F4 G4 A4 F4 E4 D4 D4 F4",
    5: "D5 C5 A4 B-4 G4 A4 F4 D4 G4 F4 G4 B-4 C5 D5 C5 B-4 C5 B-4 C5 D5 F4",
    6: "E4 F4 G4 G4 G4 G4 A4 B4 C5 G4 D5 F4 E4 E4 E4 C4 D4 E4 D4 C4 A4",
    7: "D5 B4 C5 C5 D5 B4 C5 D5 C5 B4 G4 C5 B4 A4 B4 C5 D5 E4",
    8: "D4 D4 D4 E4 F4 E4 E4 D4 C4 D4 E4 D4 E4 E4 F4 E4 E4 D4 C5",
}

# Pitch classes of each fragment's key (from the key signature and test tones).
KEY_PITCH_CLASSES = {
    1: {2, 4, 6, 7, 9, 11, 1},        # D major
    2: {1, 3, 5, 6, 8, 10, 0},        # D-flat major / B-flat minor
    3: {7, 9, 11, 0, 2, 4, 6},        # G major
    4: {5, 7, 9, 10, 0, 2, 4},        # F major / D minor
    5: {10, 0, 2, 3, 5, 7, 9},        # B-flat major / G minor
    6: {0, 2, 4, 5, 7, 9, 11},        # C major / A minor
    7: {7, 9, 11, 0, 2, 4, 6},        # G major / E minor
    8: {5, 7, 9, 10, 0, 2, 4},        # F major / D minor
}

# Appendix A: averaged ratings, test tones from an octave ABOVE the last note
# down to an octave BELOW it (15 diatonic tones). Columns = fragments 1-8.
RATINGS = [
    [2.15, 1.55, 1.85, 2.65, 4.45, 1.75, 3.70, 2.35],
    [1.85, 1.70, 1.65, 1.80, 4.40, 2.05, 4.10, 1.80],
    [2.75, 2.00, 3.55, 4.15, 5.40, 2.40, 5.15, 2.40],
    [4.80, 2.35, 2.45, 3.60, 5.45, 2.65, 4.80, 2.85],
    [3.25, 3.40, 5.00, 4.95, 5.55, 3.35, 4.60, 3.85],
    [4.55, 4.10, 5.40, 6.05, 4.15, 5.00, 4.95, 3.80],
    [5.15, 5.70, 5.00, 6.15, 5.80, 3.80, 4.80, 5.25],
    [5.50, 5.75, 5.85, 5.20, 5.35, 5.35, 4.35, 5.20],
    [5.95, 5.80, 5.85, 6.00, 3.60, 6.40, 4.25, 4.45],
    [3.50, 5.30, 5.20, 5.35, 4.95, 4.55, 3.05, 5.10],
    [3.20, 2.85, 2.75, 3.80, 2.85, 4.45, 2.90, 4.60],
    [2.15, 5.25, 3.15, 3.25, 3.15, 4.20, 2.20, 4.10],
    [2.15, 3.15, 3.15, 3.35, 1.85, 4.65, 2.05, 4.15],
    [1.75, 2.50, 1.55, 2.25, 2.15, 3.15, 1.60, 4.95],
    [1.45, 2.80, 2.20, 2.30, 2.70, 2.65, 2.00, 4.40],
]


def fragment_pitches(frag):
    return [int(m21pitch.Pitch(n).midi) for n in FRAGMENT_NOTES[frag].split()]


def test_tones(frag):
    """The 15 diatonic test tones (MIDI), highest first, as in Appendix A."""
    last = fragment_pitches(frag)[-1]
    tones = [p for p in range(last + 12, last - 13, -1) if p % 12 in KEY_PITCH_CLASSES[frag]]
    assert len(tones) == 15, (frag, len(tones))
    return tones


def table():
    """One row per (fragment, test tone): fragment, final interval, tone, rating."""
    rows = []
    for frag in range(1, 9):
        notes = fragment_pitches(frag)
        final_iv = notes[-1] - notes[-2]
        for i, tone in enumerate(test_tones(frag)):
            rows.append({"fragment": frag,
                         "final_interval": final_iv,
                         "ending": "large (skip)" if abs(final_iv) >= 9 else "small",
                         "test_tone": tone,
                         "continuation": tone - notes[-1],
                         "rating": RATINGS[i][frag - 1]})
    return rows
