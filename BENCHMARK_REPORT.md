# Benchmark Report

## Current-strategy benchmark

The current strategy was run for 100 seeded games against each of eight local
policies (800 games total). Seats alternate, starting layouts vary, and boards
have 2-6 obstacles. These are simulator results, not tournament win rates.

| Opponent | W-L-D | Avg. turns | Illegal / timeouts | P95 / P99 / max decision ms |
|---|---:|---:|---:|---:|
| Random | 88-8-4 | 18.9 | 0 / 0 | 152.861 / 200.480 / 212.252 |
| Greedy | 65-24-11 | 22.7 | 0 / 0 | 146.083 / 202.616 / 240.300 |
| Territory | 58-24-18 | 22.4 | 0 / 0 | 161.565 / 206.562 / 233.231 |
| Survival | 70-23-7 | 23.3 | 0 / 0 | 147.662 / 207.189 / 256.384 |
| Aggressive | 64-24-12 | 20.5 | 0 / 0 | 169.121 / 206.572 / 241.609 |
| Bomb-seeking | 64-22-14 | 21.3 | 0 / 0 | 150.676 / 209.061 / 267.935 |
| Bomb-defensive | 60-29-11 | 22.7 | 0 / 0 | 144.647 / 201.607 / 222.811 |
| Adversarial | 58-30-12 | 22.7 | 0 / 0 | 159.644 / 213.806 / 254.399 |

Across 800 games, the strategy scored 527 wins, 184 losses, and 89 draws
(65.9% wins), with zero illegal actions and zero 3-second timeouts. The
callback's maximum measured decision latency was 267.935 ms, below the
unchanged 450 ms internal cutoff. The synthetic 50-sample hidden-belief check
measured 84.968 ms median, 94.562 ms P95, and 104.823 ms P99/maximum. Decision
latency includes local observation construction and callback time, but excludes
WebSocket and host event-loop overhead. Hidden enemy-bomb fuse scoring uses a
uniform prior over the countdowns that could still be active.

The 57-test suite passed. An earlier 80-game smoke run on the same benchmark
seeds scored 53 wins, 18 losses, and 9 draws; the larger run supersedes it.

## Expanded pre-refinement run

Before adding exact next-turn win/loss/draw scoring, the preceding strategy
revision completed 100 games against each of the same eight opponents (800
games total). All 800 games had zero illegal actions and zero 3-second
overruns. Results are useful as a broad baseline, but are not attributed to the
final strategy revision.

| Opponent | W-L-D | Avg. turns | P95 / max decision ms |
|---|---:|---:|---:|
| Random | 83-12-5 | 19.2 | 69.094 / 115.177 |
| Greedy | 60-26-14 | 23.2 | 66.596 / 113.828 |
| Territory | 51-27-22 | 22.1 | 69.167 / 122.651 |
| Survival | 69-20-11 | 23.9 | 54.155 / 100.097 |
| Aggressive | 57-30-13 | 22.6 | 51.888 / 81.442 |
| Bomb-seeking | 62-28-10 | 20.6 | 67.148 / 126.340 |
| Bomb-defensive | 60-28-12 | 23.2 | 60.717 / 135.176 |
| Adversarial | 54-30-16 | 23.1 | 66.424 / 121.458 |

The corresponding synthetic hidden-belief check measured 100.981 ms P95 and
107.079 ms maximum.

## Previous-version comparison

A prior matched 10-game sample against random, greedy, and adversarial policies
was inconclusive: Version 1 scored 8-2-0, 8-1-1, and 5-4-1 respectively; the
then-current strategy scored 8-2-0, 5-2-3, and 6-2-2. The sample is too small
to establish a win-rate improvement. In those samples, callback latency was
substantially lower for the optimized strategy (roughly 80-106 ms maximum
versus 464-524 ms for Version 1).

## Method and limitations

- The independent `local_game.py` simulator models simultaneous movement,
  local fog-of-war observations, remembered trails, pickup lifecycle, private
  bomb countdowns, explosions, and match endings. It is not the organizer's
  engine.
- An earlier 1,000-game-per-opponent attempt was stopped before completion;
  the later requested 800-game run completed and is reported above.
- **Live WebSocket run on the current strategy:** The refreshed official
  Python client completed 100 matches against the deployed mock endpoint.
  Results were 61 wins, 14 draws, and 25 losses (197 points). Games ended
  mostly by `NO_MOVES`, with one `BLAST` win and one `DRAW_BLAST`. The captured
  output contained no server errors or client-reported timeouts. This is a
  live endpoint result, but not an independently verified organizer production
  benchmark.
- Two preceding one-game smoke tests on the same endpoint produced one win
  (`NO_MOVES`, turn 19) and one draw (`DRAW_NO_MOVES`, turn 26).
- This was a mock deployment, not an independently verified organizer
  production endpoint. One match does not establish a win rate or test all
  server behaviors.
- The participant guide says obstacles survive explosions, while the starter
  SDK note says they are destroyed. The simulator follows the participant
  guide; the one deployed match did not test this behavior, so confirm it with
  an explosion match when possible.
- The agent itself did not exceed the 3-second local decision limit in either
  completed benchmark run. Local latency measurements do not include network
  or server overhead.

Reproduce the 800-game benchmark with:

```bash
.venv/bin/python benchmark_full.py --matches 100 --agent-version current
```
