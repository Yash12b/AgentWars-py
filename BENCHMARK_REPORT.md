# Benchmark Report

## Local seeded benchmark

Run with:

```bash
.venv/bin/python benchmark_local.py
```

## Actual results

- Sample: 200 seeded local matches, 100 against random and 100 against a
  maximum-mobility greedy policy. Starting pairs are symmetric and two cells
  apart; side order varies. Each board has 2-6 fixed obstacles.
- Random-opponent benchmark: 94 wins, 5 losses, 1 draw (94.0% wins).
- Greedy-mobility benchmark: 85 wins, 14 losses, 1 draw (85.0% wins).
- Average match length: 18.2 turns against random; 21.2 against greedy.
- Illegal actions: 0 in 3,736 agent decisions.
- Decision latency: median 3.424 ms, p95 12.410 ms, worst 19.265 ms.

The benchmark exposes the opponent position each turn and omits pickup and
bomb mechanics. It is not a full fog-of-war game engine and does not establish
an official server win rate. Earlier figures in this file were from a harness
with invalid start spacing; they have been superseded and are not comparable.
