# Modeling Melodic Expectation with Statistical Learning

Code for my Music 108 (Music Perception & Cognition, UC Berkeley, Fall 2026) final project.

**Thesis.** Listeners expect a melody to reverse direction after any large leap, yet real melodies reverse only when the leap carries them away from the middle of their range (von Hippel & Huron 2000; von Hippel 2002). This mismatch is what statistical learning predicts if listeners learn interval patterns without tracking where a melody sits in its range. A model trained on intervals alone should expect post-skip reversal, as listeners do; a model trained on pitch should learn regression to the mean, as the melodies themselves show.

## Data
The Essen Folksong Collection as bundled with [music21](https://web.mit.edu/music21/) (European collections only; the two Chinese `han` collections are excluded). 7,188 melodies, 349,880 notes, split 80/20 by whole melodies with a fixed seed (`data/split.json`).

## Notebooks
| Notebook | What it does |
|---|---|
| `01_setup_and_data.ipynb` | Loads the corpus, splits it, checks interval sizes, and replicates von Hippel & Huron's (2000) Study 1 skip classification on the real melodies |
| `02_...` | (next) pitch-based and interval-only Markov models |

## Run it
```bash
pip install -r requirements.txt
jupyter notebook 01_setup_and_data.ipynb
```
`data/essen_melodies.json` is a cache of the parsed corpus. Delete it to re-parse from music21 (about 4 minutes).

## Layout
```
src/essen.py    corpus loading, train/test split, intervals
src/skips.py    von Hippel & Huron (2000) skip classification
data/           parsed corpus cache and the train/test split
figures/        figures used in the paper
```

## References
- Pearce, M. T., & Wiggins, G. A. (2006). Expectation in melody: The influence of context and learning. *Music Perception*, 23(5), 377–405.
- von Hippel, P., & Huron, D. (2000). Why do skips precede reversals? The effect of tessitura on melodic structure. *Music Perception*, 18(1), 59–85.
- von Hippel, P. T. (2002). Melodic-expectation rules as learned heuristics. *Proceedings of the 7th International Conference on Music Perception and Cognition*, Sydney.
- Huron, D. (2006). *Sweet Anticipation: Music and the Psychology of Expectation*. MIT Press.
