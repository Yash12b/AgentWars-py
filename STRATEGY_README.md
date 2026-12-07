# Isolation Arena Strategy

## Entry point

The official `play.py` callbacks remain the protocol entry point. Strategy
implementation is in `strategy.py`; `client/` is not modified.

## Decision model

- Uses the official `BoardState.legal_moves()` API as the legal action authority.
- Scores flood-fill area, immediate mobility, 8-neighbor Voronoi territory,
  pickup distance, and active-bomb risk.
- Evaluates visible opponent moves and a reachability belief over hidden
  opponent positions, scoring joint actions with weighted expectation and a
  conservative worst-case component.
- Resolves same-destination collisions by leaving both agents at their
  start-of-turn positions and blocking the shared destination; successful
  joint moves trail both departure cells.
- Applies a 450 ms internal cutoff, leaving additional SDK and network margin
  below the 3000 ms deadline. If no time budget remains, it returns the first
  legal move without further search.
- Logs a concise error type and uses the first legal move as an exception
  fallback at the callback boundary.

## Bomb handling

Bomb placement is only considered when it has a clear tactical value. The
strategy checks that the 3x3 blast is escapable, prefers countdowns that allow
the owner to leave the blast, and avoids early placement in large open areas.

## Run

```bash
source .venv/bin/activate
TEAM_TOKEN='paste-your-team-token-here' python3 play.py
```

Replace the quoted placeholder with your token; do not type angle brackets.
If a token has been exposed in chat or logs, rotate it before reuse.
