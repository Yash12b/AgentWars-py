# Isolation Arena Strategy

## Entry point

The official `play.py` callbacks remain the protocol entry point. Strategy
implementation is in `strategy.py`; `client/` is not modified.

## Decision model

- Uses the official `BoardState.legal_moves()` API as the legal action authority.
- Scores flood-fill area, immediate mobility, 8-neighbor Voronoi territory,
  pickup distance, and active-bomb risk.
- Prioritizes forced next-turn wins, losses, and mutual blocks over spatial
  heuristics so territory cannot outweigh a terminal outcome.
- Scores an in-zone detonation on the current move as a terminal outcome when
  the owner fuse is known; for a hidden fuse, it weights the risk across legal
  countdowns still consistent with the bomb remaining active.
- Evaluates visible opponent moves and a reachability belief over hidden
  opponent positions, scoring joint actions with weighted expectation and a
  conservative worst-case component.
- Clusters large hidden-location sets into spatially weighted scenarios to
  bound the joint-action workload. Long-hidden beliefs are limited to the
  connected component reachable from the last-seen position through known
  traversable cells, without treating our current tile as traversable.
- After the opponent has been unseen for four or more turns, values
  unvisited cells in the reachable region at 75% of a visited cell to reduce
  optimism about unknown terrain.
- Resolves same-destination collisions by leaving both agents at their
  start-of-turn positions and blocking the shared destination; successful
  joint moves trail both departure cells.
- For the three highest-ranked candidates against a visible opponent, runs a
  deadline-bounded adversarial movement continuation for one more simultaneous
  turn. It branches over both players' moves and models collision/trail rules;
  it does not simulate future bomb placement or pickup events. The continuation
  is skipped when a pickup, held bomb, or active bomb is present.
- Applies a 450 ms internal cutoff, leaving additional SDK and network margin
  below the 3000 ms deadline. If the per-turn deadline is omitted, the timeout
  from match setup is used but capped at 3000 ms. If no time budget remains, it
  returns the first legal move without further search.
- Logs a concise error type and uses the first legal move as an exception
  fallback at the callback boundary.
- Tracks globally visible bomb events and pickup appearance to invalidate
  stale remembered trails, including cells outside current vision.

## Bomb handling

Bomb placement is only considered when it has a clear tactical value. The
strategy searches for a self-avoiding route that leaves the 3x3 blast before
detonation, and rejects placement if a visible opponent can also escape by the
selected countdown. It prefers the shortest fuse that traps the opponent while
leaving the owner a safe route. It can also clear a trail choke if the player
is in a small pocket, the blast opens a substantially larger region, and a
safe escape route exists. Fixed obstacles are never treated as blast-cleared.
It does not use a bomb against a hidden opponent. When evaluating a currently
active bomb, the strategy respects the known detonation turn or models the
remaining possible hidden fuses.

## Validation harness

`local_game.py` is test-only. It models simultaneous actions, player-local
5x5 observations, trails, delayed pickup, the private countdown, bomb blocking,
post-movement explosions, and match endings. `benchmark_full.py` compares the
agent with eight local heuristic opponents. Neither file replaces the official
server, and the simulator's rules still require event-server verification.

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python benchmark_full.py --matches 125
```

The benchmark runs 1,000 total games across eight local opponent policies.
Its results are simulator-only and do not establish tournament win rates.

The decision search uses bounded spatial area and joint action enumeration,
with a one-turn movement minimax continuation for a small visible-opponent
candidate set. It does not use MCTS or learned inference.

## Run

```bash
source .venv/bin/activate
TEAM_TOKEN='paste-your-team-token-here' python3 play.py
```

Replace the quoted placeholder with your token; do not type angle brackets.
If a token has been exposed in chat or logs, rotate it before reuse.
