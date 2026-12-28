# Chess Atlas

[Interactive study](https://www.anidg.com/chess-atlas/) · [Results for all 30 settings](results.json)

I wanted to find chess players who make similar decisions. My first question was how often the same ten names would come back if I gave the model another thousand games.

The answer depended on where I drew the line between the two samples.

| How I split each player's 2,000 games | Mean names in common out of 10 |
| --- | ---: |
| First 1,000 vs. next 1,000 | 6.650 |
| Shuffle, then split in half, averaged over five shuffles | 8.605 |

Shuffling added **1.955 names** on average. Overlap rose for 72 players, stayed the same for five and fell for three. Both tests rebuilt every player's profile on each side of the split. Each player had the same 79 possible neighbours.

Suppose I switch from the Sicilian to the French halfway through a season. A shuffle puts both openings in both samples. An earlier-vs-later split preserves the switch. For a tool that recommends players as new games come in, I'd report the chronological result first.

## Reproduce the comparison

From the repository root, with Python 3.12 and NumPy:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python evaluate.py
```

The last command prints the two 1,000-game, top-ten comparisons and regenerates [results.json](results.json). The replay test skips until you compile the C++ program below.

[histograms.csv](histograms.csv) contains anonymous paired counts. For a given pool, sample size and list length, a row counts players with the same chronological overlap and the same sum of five shuffled overlaps. Divide that sum by five before taking the difference. Pairing survives within a setting. There is no player key across settings.

I resampled 80 player differences with replacement 10,000 times. The middle 95% of bootstrap means ran from **1.665 to 2.255** additional names. Players share candidates, so I treat this as a descriptive range. It does not measure uncertainty from selecting a different cohort.

## How the matching works

1. [extract.cpp](extract.cpp) replays a game from one side's perspective. It skips the first eight moves per side and forced replies. For each decision, it records piece locations and compares 16 attributes of the played move with their average across legal alternatives. A capture counts less when most legal moves are captures.
2. [model.py](model.py) pools those observations by colour and phase. It shrinks colour-specific frequencies toward the player's overall frequencies and estimates within-player noise from game-level residuals. It ranks normalised profiles by cosine similarity.
3. [aggregate.py](aggregate.py) counts shared names regardless of rank. [evaluate.py](evaluate.py) compares the splits using those counts.

To exercise the replay and retrieval code on a small example, run:

```sh
g++ -std=c++17 -O2 extract.cpp -o extract
python -m unittest -v
python example.py
```

The example uses short illustrative lines. It shows the data flow and has no bearing on the study estimates. The SAN parser and move generator come from [Disservin's chess-library](https://github.com/Disservin/chess-library), version 0.9.12. The [vendored header](vendor/chess.hpp) includes its MIT licence.

## Study population and limits

I used 168,000 distinct Lichess games from 2018–2024, drawn from the python-wizard/chess_neural_networks and VivenPuthenpurayil/chess-graph collections. I excluded games between eligible accounts and reserved each player's latest 100 games for a separate audit. The remaining 2,000 games per player formed two blocks separated by date. The cutoff date varied by player.

For shorter histories I took the games closest to the cutoff. I varied the sample size (50, 100, 250, 500 or 1,000), list length (3, 5 or 10) and candidate pool (79 peers rebuilt each time or 500 fixed reference profiles). Shuffling increased mean overlap in 29 of the 30 settings. The exception was the fixed pool with 50 games and ten neighbours. These comparisons reuse the same 80 active players.

Stable recommendations can still be poor style matches. The test measures repeatability. It cannot distinguish changes in repertoire from changes in opponents, time controls or other factors.

The public counts reproduce the statistical comparison. Rebuilding the original rankings requires game histories and the fixed reference archive, which are excluded from this repository.
