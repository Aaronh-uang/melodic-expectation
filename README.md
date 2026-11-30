# Modeling Melodic Expectation with Statistical Learning

Code for my Music 108 (Music Perception & Cognition, UC Berkeley, Fall 2026) final project.

**Thesis.** Listeners expect a melody to reverse direction after any large leap, yet real melodies reverse only when the leap carries them away from the middle of their range (von Hippel & Huron 2000; von Hippel 2002). This mismatch is what statistical learning predicts if listeners learn interval patterns without tracking where a melody sits in its range. A model trained on intervals alone should expect post-skip reversal, as listeners do; a model trained on pitch should learn regression to the mean, as the melodies themselves show.

## Data
The Essen Folksong Collection as bundled with [music21](https://web.mit.edu/music21/) (European collections only; the two Chinese `han` collections are excluded). 7,188 melodies, 349,880 notes, split 80/20 by whole melodies with a fixed seed (`data/split.json`).

## Notebooks
| Notebook | What it does |
|---|---|
| `corpus_and_skip_replication.ipynb` | Loads the corpus, splits it, checks interval sizes, and replicates von Hippel & Huron's (2000) Study 1 skip classification on the real melodies |
| `markov_models_skip_test.ipynb` | Trains the interval-only and range-aware Markov models, scores per-note surprise on the test melodies, and tests what each model expects after a skip |
| `generated_melodies.ipynb` | Generates melodies from each model ("Markov twins") and checks whether they reproduce the corpus skip pattern and range |
| `listener_ratings_schellenberg.ipynb` | Tests both models against Schellenberg's (1996) listener ratings of 120 continuation tones |
| `listener_direction_vonhippel.ipynb` | Re-runs von Hippel's (2002) up/down prediction experiment on both models and compares them with 28 musicians |

## Run it
```bash
pip install -r requirements.txt
jupyter notebook corpus_and_skip_replication.ipynb
```
`data/essen_melodies.json` is a cache of the parsed corpus. Delete it to re-parse from music21 (about 4 minutes).

## Layout
```
src/essen.py    corpus loading, train/test split, intervals
src/skips.py    von Hippel & Huron (2000) skip classification
src/markov.py   the two variable-order Markov models and melody generation
src/schellenberg.py  Schellenberg (1996) Exp. 1 fragments (transcribed) and listener ratings
src/vonhippel2002.py von Hippel (2002) stimulus generator and musicians' results (read from his Fig. 1)
data/           parsed corpus cache and the train/test split
figures/        figures used in the paper
```

## References
- Pearce, M. T., & Wiggins, G. A. (2006). Expectation in melody: The influence of context and learning. *Music Perception*, 23(5), 377–405.
- von Hippel, P., & Huron, D. (2000). Why do skips precede reversals? The effect of tessitura on melodic structure. *Music Perception*, 18(1), 59–85.
- von Hippel, P. T. (2002). Melodic-expectation rules as learned heuristics. *Proceedings of the 7th International Conference on Music Perception and Cognition*, Sydney.
- Schellenberg, E. G. (1996). Expectancy in melody: Tests of the implication-realization model. *Cognition*, 58, 75–125.
- Huron, D. (2006). *Sweet Anticipation: Music and the Psychology of Expectation*. MIT Press.
