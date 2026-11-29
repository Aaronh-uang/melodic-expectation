"""Load the Essen Folksong Collection (bundled with music21) as pitch sequences.

Each melody becomes a dict:
    id          e.g. "fink0_12"
    collection  the Essen sub-collection file it came from (e.g. "fink0")
    title       the song title from the ABC header (may be empty)
    pitches     list of MIDI pitch numbers, ties merged, rests removed
    segments    the same notes split wherever a rest occurs; intervals are only
                counted inside a segment (von Hippel & Huron 2000 exclude
                intervals that cross a rest)

Parsing all ~8,400 melodies takes about 4 minutes, so the result is cached to
data/essen_melodies.json and later loads are instant.
"""

import glob
import json
import os
import random

# Files in music21's essenFolksong folder that are not real song collections.
SKIP_FILES = {"test0.abc", "test1.abc", "teste.abc", "testd.abc", "folkHaydn.abc"}

# The two "han" files are Chinese folk songs. Our thesis is about listeners
# enculturated in Western (European) music, so they are excluded by default.
NON_EUROPEAN = {"han1", "han2"}


def _essen_dir():
    from music21 import corpus
    return os.path.join(os.path.dirname(corpus.__file__), "..", "corpus", "essenFolksong")


def _melody_from_score(score):
    """Return (pitches, segments) for one parsed song."""
    from music21 import note

    part = score.parts[0] if score.parts else score
    flat = part.stripTies().flatten().notesAndRests

    segments, current = [], []
    for el in flat:
        if isinstance(el, note.Note):
            current.append(int(el.pitch.midi))
        elif isinstance(el, note.Rest):
            if current:
                segments.append(current)
            current = []
        # chords do not occur in these monophonic folk songs; ignore if any
    if current:
        segments.append(current)

    pitches = [p for seg in segments for p in seg]
    return pitches, segments


def parse_corpus(verbose=True):
    """Parse every Essen collection file with music21 (slow, ~4 min)."""
    from music21 import converter

    melodies = []
    for path in sorted(glob.glob(os.path.join(_essen_dir(), "*.abc"))):
        fname = os.path.basename(path)
        if fname in SKIP_FILES:
            continue
        collection = fname[:-4]
        opus = converter.parse(path)
        scores = opus.scores if hasattr(opus, "scores") else [opus]
        for i, score in enumerate(scores):
            pitches, segments = _melody_from_score(score)
            if len(pitches) < 2:
                continue
            title = ""
            if score.metadata is not None and score.metadata.title:
                title = str(score.metadata.title)
            melodies.append({
                "id": f"{collection}_{i}",
                "collection": collection,
                "title": title,
                "pitches": pitches,
                "segments": segments,
            })
        if verbose:
            print(f"{fname:<14} {len(scores):>4} songs", flush=True)
    return melodies


def load_corpus(cache_path="data/essen_melodies.json", european_only=True, rebuild=False):
    """Load melodies from the cache, parsing the corpus first if needed."""
    if rebuild or not os.path.exists(cache_path):
        melodies = parse_corpus()
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        with open(cache_path, "w") as f:
            json.dump(melodies, f)
    else:
        with open(cache_path) as f:
            melodies = json.load(f)

    if european_only:
        melodies = [m for m in melodies if m["collection"] not in NON_EUROPEAN]
    return melodies


def train_test_split(melodies, test_fraction=0.2, seed=189):
    """Split by whole melodies (never inside a song) with a fixed seed."""
    shuffled = melodies[:]
    random.Random(seed).shuffle(shuffled)
    n_test = int(round(len(shuffled) * test_fraction))
    return shuffled[n_test:], shuffled[:n_test]


def intervals(segment):
    """Signed semitone intervals between consecutive notes of one segment."""
    return [b - a for a, b in zip(segment, segment[1:])]
