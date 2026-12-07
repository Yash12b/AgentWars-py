# Benchmark Report

## Final-strategy check

The final strategy was run for 10 seeded games against each of eight local
policies (80 games total). Seats alternate, starting layouts vary, and boards
have 2-6 obstacles. These are small-sample simulator results, not tournament
win rates.

| Opponent | W-L-D | Avg. turns | Illegal / timeouts | P95 / max decision ms |
|---|---:|---:|---:|---:|
| Random | 9-1-0 | 18.0 | 0 / 0 | 59.435 / 78.648 |
| Greedy | 5-4-1 | 21.7 | 0 / 0 | 57.275 / 100.342 |
| Territory | 3-3-4 | 23.7 | 0 / 0 | 60.769 / 77.539 |
| Survival | 5-5-0 | 23.2 | 0 / 0 | 55.978 / 94.663 |
| Aggressive | 6-2-2 | 22.6 | 0 / 0 | 43.947 / 57.756 |
| Bomb-seeking | 8-1-1 | 17.6 | 0 / 0 | 59.008 / 74.746 |
| Bomb-defensive | 6-1-3 | 24.1 | 0 / 0 | 60.116 / 97.872 |
| Adversarial | 7-2-1 | 20.2 | 0 / 0 | 63.148 / 105.314 |

Across 80 games, the final strategy had 49 wins, 19 losses, and 12 draws. The
53-test suite passed. The 50-sample synthetic hidden-belief timing check
measured 81.109 ms P95 and 81.202 ms maximum. Decision latency includes local
observation construction and callback time, but excludes WebSocket and host
event-loop overhead. Hidden enemy-bomb fuse scoring uses a uniform prior over
the countdowns that could still be active.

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
- The attempted 1,000-game final-strategy run was stopped before completion.
  Final-code results above are from 80 games; the 800-game run predates the
  terminal-scoring refinement.
- **Deployed WebSocket smoke test on the preceding strategy revision:** The
  SDK connected to the supplied `wss://agentwars.in/ws/agent` endpoint and
  completed one tournament match: draw by `DRAW_NO_MOVES` on turn 20
  (W=0, D=1, L=0; 1 point). It confirms end-to-end lobby, match, action, and
  completion handling for one game only; it was not rerun after the
  Gemini-audit fixes.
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

Reproduce the expanded benchmark with:

```bash
.venv/bin/python benchmark_full.py --matches 125 --agent-version current
```
