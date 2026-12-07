# Isolation Arena Strategy

## Entry point

The official `play.py` callbacks remain the protocol entry point. Strategy
implementation is in `strategy.py`; `client/` is not modified.

## Decision model

- Uses the official `BoardState.legal_moves()` API as the legal action authority.
- Scores flood-fill area, immediate mobility, 8-neighbor Voronoi territory,
  pickup distance, and active-bomb risk.
- Evaluates visible opponent moves and plausible hidden locations as a joint
  simultaneous-action model.
- Resolves same-destination collisions by leaving both agents at their
  start-of-turn positions and blocking the shared destination.
- Applies a 450 ms internal cutoff, leaving additional SDK and network margin
  below the 3000 ms deadline.
- Returns the first legal move immediately and catches callback exceptions at
  the entry point to preserve a valid fallback.

## Bomb handling

Bomb placement is only considered when it has a clear tactical value. The
strategy checks that the 3x3 blast is escapable, prefers countdowns that allow
the owner to leave the blast, and avoids early placement in large open areas.

## Run

```bash
source .venv/bin/activate
TEAM_TOKEN=<your-team-token> python3 play.py
```
