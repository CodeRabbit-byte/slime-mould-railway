# Railway from a population map

An entry for [Beat the slime mould](https://github.com/LordSecretive/beat-the-slime-mould). `entry.py` reads where people live and designs a railway with as little track as it can.

```
python entry.py city.json network.json
```

Needs Python 3.12 and `pip install -r requirements.txt`. It uses two threads, fixed random seeds and fixed step counts.

## How it works

1. Start from the shortest tree that joins all 50 population peaks.
2. Improve it with simulated annealing. Each step moves, adds, splits, merges, reroutes or removes a piece of track, and is kept or undone by its effect on total length and on three targets.
3. The targets are fixed for every city: 73.7% of people within 1 km of track, a mean detour under 1.39, and under 3.3% of track where one break strands a peak.
4. Two searches run side by side. The better one gets four short extra rounds.

## Results

| Cities | Score | Real railway beaten |
|---|---|---|
| 5 practice cities | 57.7 | 5 of 5 |
| Philadelphia, Taipei and Toronto, built with `city.py` | 110.5 | 3 of 3 |

One long search needed about 3% less track than six short restarts with the same number of steps (333 km against 343 km, averaged over four cities).

## Why those targets

The real railway's figures are hidden from the entry, and missing any one of them scores 150. I built extra cities with the kit's `city.py` and measured their real railways. Strict detour and cut-off targets turned out to add little track, so they are set to beat nearly all of those railways. Coverage is a compromise: it varied from about 23% to 80% between cities, and I found nothing in the population map that predicted it well.

## Where it fails

Cities whose real railway already reaches more than 73.7% of people, such as London, Paris or Barcelona. The entry misses the coverage test there and scores 150. It also overbuilds where the real railway is short, such as Rio de Janeiro or Cape Town, so it wins little there.
