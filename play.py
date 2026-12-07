"""AgentWars Python starter entry point.

Edit `setup_match`, `on_turn`, and `on_match_end` below to implement your bot.
Configure SERVER_URL, TEAM_NAME, TEAM_TOKEN, and VIEWER_PORT via env vars.
Do NOT modify anything inside `client/`.

Available Actions (returned by `on_turn`):

1. `move(direction)`
    Moves your agent 1 tile in the given compass direction:
    `'N'`, `'NE'`, `'E'`, `'SE'`, `'S'`, `'SW'`, `'W'`, or `'NW'`.
    - Leaves a permanent trail on the tile you moved from.
    - Cannot move out of bounds, into obstacles, into existing trails,
      or onto the opponent's current tile (`state.board.legal_moves()` lists valid moves).
    - Stepping onto the center tile `(4, 4)` when `state.pickup` is `True`
      picks up the bomb (`state.has_bomb` becomes `True`).

2. `place_bomb(countdown)`
    Places a bomb on your current tile with a fuse of `2`, `3`, `4`, or `5` turns.
    - Requires `state.has_bomb` to be `True` (otherwise the server rejects it).
    - Consumes your turn: you stay in place and do not leave a new trail.
    - When the countdown reaches `0`, it detonates in a 3x3 blast centered on
      the bomb's tile, destroying trails and obstacles and eliminating any agent
      caught inside (hitting both agents results in a draw).
"""

from __future__ import annotations

import random
from typing import Any

from client import (
    Action,
    EndInfo,
    StartInfo,
    TurnState,
    move,
    place_bomb,
    run_agent,
)
from strategy import choose_action

# Persistent state shared across all matches in a session.
tournament_state: dict[str, Any] = {
    "matches": 0,
    "wins": 0,
    "draws": 0,
    "losses": 0,
}


def setup_match(
    start: StartInfo,
    tournament_state: dict[str, Any],
) -> dict[str, Any]:
    """Called once when a match starts. Return your per-match state."""
    return {
        "match_id": start.match_id,
        "you": start.you,
        "pos": start.pos,
        "opp_start": start.opp_start,
        "obstacles": list(start.obstacles),
        "turn_timeout_ms": start.turn_timeout_ms,
        "rng": random.Random(start.match_id.__hash__()),
        "opp_last_seen_turn": 0,
        "own_bomb_placed_turn": None,
        "own_bomb_countdown": None,
        "last_reason": "fallback",
        "last_score": None,
    }


def on_turn(
    state: TurnState,
    match_state: dict[str, Any],
    tournament_state: dict[str, Any],
) -> Action:
    """Called each turn. Return `move(direction)` or `place_bomb(countdown)`."""
    if state.opp is not None:
        match_state["opp_last_seen_turn"] = state.t
    cutoff_ms = max(100.0, min(450.0, state.deadline_ms - 200.0))
    try:
        action = choose_action(state, match_state, cutoff_ms)
    except Exception:
        legal = state.board.legal_moves()
        if legal:
            return move(legal[0])
        return move("N")
    if action.kind == "BOMB":
        match_state["own_bomb_placed_turn"] = state.t
        match_state["own_bomb_countdown"] = action.cd
    return action


def on_match_end(
    end: EndInfo,
    match_state: dict[str, Any],
    tournament_state: dict[str, Any],
) -> None:
    """Called when a match finishes. Update `tournament_state` across matches."""
    tournament_state["matches"] += 1
    if end.is_draw:
        tournament_state["draws"] += 1
    elif end.is_win:
        tournament_state["wins"] += 1
    else:
        tournament_state["losses"] += 1


if __name__ == "__main__":
    run_agent(setup_match, on_turn, on_match_end, tournament_state)
