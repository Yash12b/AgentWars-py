"""Fast deterministic strategy for AgentWars Isolation Arena.

This module deliberately uses only the standard library and a single bounded
candidate evaluation path.  It does not call the network or an external model.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Sequence

from client import (
    Action,
    CENTRE,
    DIR_DELTAS,
    Coord,
    Direction,
    TurnState,
    move,
    place_bomb,
)

BOARD_SIZE = 9
MAX_DECISION_MS = 450.0


def in_bounds(coord: Coord, size: int = BOARD_SIZE) -> bool:
    r, c = coord
    return 0 <= r < size and 0 <= c < size


def neighbours(coord: Coord, size: int = BOARD_SIZE) -> list[Coord]:
    r, c = coord
    result: list[Coord] = []
    for dr, dc in DIR_DELTAS.values():
        nxt = (r + dr, c + dc)
        if in_bounds(nxt, size):
            result.append(nxt)
    return result


def destination(pos: Coord, direction: Direction) -> Coord | None:
    dr, dc = DIR_DELTAS[direction]
    nxt = (pos[0] + dr, pos[1] + dc)
    return nxt if in_bounds(nxt) else None


def flood_region(
    start: Coord,
    blocked: set[Coord],
    size: int = BOARD_SIZE,
) -> set[Coord]:
    if start in blocked:
        return set()
    seen = {start}
    queue = deque([start])
    while queue:
        cur = queue.popleft()
        for nxt in neighbours(cur, size):
            if nxt not in blocked and nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return seen


def voronoi(
    us: Coord,
    opp: Coord,
    blocked: set[Coord],
) -> tuple[int, int, int]:
    """Return (our cells, opponent cells, contested cells) for 8-neighbor terrain."""
    dist_us: dict[Coord, int] = {us: 0}
    dist_opp: dict[Coord, int] = {opp: 0}
    queue_u = deque([us])
    queue_o = deque([opp])
    while queue_u:
        cur = queue_u.popleft()
        for nxt in neighbours(cur):
            if nxt in blocked or nxt in dist_us:
                continue
            dist_us[nxt] = dist_us[cur] + 1
            queue_u.append(nxt)
    while queue_o:
        cur = queue_o.popleft()
        for nxt in neighbours(cur):
            if nxt in blocked or nxt in dist_opp:
                continue
            dist_opp[nxt] = dist_opp[cur] + 1
            queue_o.append(nxt)
    ours = opps = contested = 0
    for cell in set(dist_us) | set(dist_opp):
        if cell in blocked:
            continue
        du = dist_us.get(cell)
        do = dist_opp.get(cell)
        if du is not None and do is None:
            ours += 1
        elif do is not None and du is None:
            opps += 1
        elif du is not None and do is not None:
            if du < do:
                ours += 1
            elif do < du:
                opps += 1
            else:
                contested += 1
    return ours, opps, contested


def _blocked_for_position(state: TurnState) -> set[Coord]:
    board = state.board
    blocked = set(board.obstacles)
    blocked.update(board.trails)
    if state.opp is not None:
        blocked.add(state.opp)
    if state.placed is not None:
        blocked.add(state.placed.pos)
    return blocked


def _opponent_locations(state: TurnState, match_state: dict) -> list[Coord]:
    if state.opp is not None:
        return [state.opp]
    last = state.board.opp_last_seen
    if last is None:
        last = match_state.get("opp_start")
    if last is None:
        return []
    elapsed = max(1, state.t - int(match_state.get("opp_last_seen_turn", 0)))
    blocked = _blocked_for_position(state)
    blocked.discard(last)
    reachable: set[Coord] = {last}
    if elapsed > 10:
        reachable = {
            (r, c)
            for r in range(state.board.size)
            for c in range(state.board.size)
            if (r, c) not in blocked and not state.board.in_vision(r, c)
        }
    else:
        for _ in range(elapsed):
            frontier: set[Coord] = set()
            for cur in reachable:
                for nxt in neighbours(cur, state.board.size):
                    if nxt not in blocked and nxt != cur:
                        frontier.add(nxt)
            reachable = frontier
            if not reachable:
                break

    # A hidden opponent cannot currently occupy any cell in our vision window.
    reachable = {
        cell for cell in reachable
        if not state.board.in_vision(*cell) and cell != state.pos
    }
    if not reachable:
        return []
    return sorted(reachable)


def _opponent_actions(
    state: TurnState,
    opponent_pos: Coord,
) -> list[tuple[Coord, float]]:
    board = state.board
    blocked = set(board.obstacles) | set(board.trails)
    if state.placed is not None:
        blocked.add(state.placed.pos)
    blocked.add(state.pos)
    blocked.discard(opponent_pos)

    actions: list[tuple[Coord, float]] = []
    for nxt in neighbours(opponent_pos, board.size):
        if nxt in blocked:
            continue
        region = flood_region(nxt, blocked | {opponent_pos}, board.size)
        mobility = len(region)
        actions.append((nxt, float(mobility)))

    if not actions:
        return []

    max_mobility = max(score for _, score in actions)
    weighted: list[tuple[Coord, float]] = []
    for pos, score in actions:
        weight = 0.25 + 0.75 * (score / max_mobility if max_mobility else 0.0)
        if pos == CENTRE and state.pickup:
            weight += 1.0
        weighted.append((pos, weight))
    weight_sum = sum(weight for _, weight in weighted)
    return [(pos, weight / weight_sum) for pos, weight in weighted]


def _resolve_joint_moves(
    state: TurnState,
    own_dest: Coord,
    opponent_start: Coord,
    opponent_dest: Coord,
) -> tuple[Coord, Coord, set[Coord]]:
    blocked = set(state.board.obstacles) | set(state.board.trails)
    if state.placed is not None:
        blocked.add(state.placed.pos)

    if own_dest == opponent_dest:
        blocked.add(own_dest)
        blocked.add(opponent_start)
        return state.pos, opponent_start, blocked

    blocked.add(state.pos)
    blocked.add(opponent_start)
    blocked.add(opponent_dest)
    return own_dest, opponent_dest, blocked


def _joint_score(
    state: TurnState,
    own_dest: Coord,
    opponent_start: Coord,
    opponent_dest: Coord,
) -> float:
    own_pos, opp_pos, blocked = _resolve_joint_moves(
        state,
        own_dest,
        opponent_start,
        opponent_dest,
    )

    region = flood_region(own_pos, blocked, state.board.size)
    mobility = sum(
        1 for cell in neighbours(own_pos, state.board.size)
        if cell not in blocked
    )
    ours, opps, contested = voronoi(own_pos, opp_pos, blocked)
    centre_distance = abs(own_pos[0] - 4) + abs(own_pos[1] - 4)
    pickup = 18.0 - 2.5 * centre_distance if state.pickup else 0.0
    if own_pos == CENTRE and state.pickup:
        pickup += 100.0
    if state.placed is not None and own_pos in blast_cells(state.placed.pos):
        pickup -= 40.0

    return (
        3.0 * len(region)
        + 8.0 * mobility
        + 2.0 * ours
        - 1.5 * opps
        + 0.5 * contested
        + pickup
    )


def blast_cells(pos: Coord) -> set[Coord]:
    return {
        (r, c)
        for r in range(pos[0] - 1, pos[0] + 2)
        for c in range(pos[1] - 1, pos[1] + 2)
        if in_bounds((r, c))
    }


def can_escape_bomb(
    state: TurnState,
    bomb_pos: Coord,
    countdown: int,
) -> bool:
    blast = blast_cells(bomb_pos)
    blocked = set(state.board.obstacles) | set(state.board.trails)
    blocked.add(bomb_pos)
    if state.opp is not None:
        blocked.add(state.opp)
    if state.placed is not None:
        blocked.discard(state.placed.pos)
    reachable = {state.pos}
    for _ in range(countdown):
        nxt: set[Coord] = set()
        for cur in reachable:
            for cell in neighbours(cur, state.board.size):
                if cell not in blocked:
                    nxt.add(cell)
        reachable = nxt
        if reachable - blast:
            return True
    return False


def choose_bomb_action(state: TurnState) -> Action | None:
    if not state.has_bomb:
        return None
    board = state.board
    blocked = set(board.obstacles) | set(board.trails)
    if state.placed is not None:
        blocked.discard(state.placed.pos)

    candidate_region = flood_region(state.pos, blocked)
    if len(candidate_region) < 12:
        return None

    for countdown in (3, 4, 5, 2):
        if can_escape_bomb(state, state.pos, countdown):
            if state.opp is not None:
                blast = blast_cells(state.pos)
                if state.opp in blast:
                    return place_bomb(countdown)
            if state.t >= 12 and len(candidate_region) <= 25:
                return place_bomb(countdown)
    return None


def candidate_score(
    state: TurnState,
    own_pos: Coord,
    opponent_pos: Coord | None,
) -> tuple[float, dict[str, float]]:
    board = state.board
    blocked = set(board.obstacles) | set(board.trails)
    blocked.discard(own_pos)
    if opponent_pos is not None:
        blocked.add(opponent_pos)
    if state.placed is not None:
        blocked.add(state.placed.pos)
    blocked.add(state.pos)

    region = flood_region(own_pos, blocked)
    mobility = len([n for n in neighbours(own_pos) if n not in blocked])

    ours = opps = contested = 0
    if opponent_pos is not None:
        ours, opps, contested = voronoi(own_pos, opponent_pos, blocked)

    centre_distance = abs(own_pos[0] - 4) + abs(own_pos[1] - 4)
    pickup_score = 0.0
    if state.pickup:
        pickup_score = 18.0 - 2.5 * centre_distance
    if own_pos == CENTRE and state.pickup:
        pickup_score += 100.0

    bomb_risk = 0.0
    if state.placed is not None:
        if own_pos in blast_cells(state.placed.pos):
            bomb_risk -= 40.0

    score = (
        3.0 * len(region)
        + 8.0 * mobility
        + 2.0 * ours
        - 1.5 * opps
        + 0.5 * contested
        + pickup_score
        + bomb_risk
    )
    components = {
        "region": float(len(region)),
        "mobility": float(mobility),
        "ours": float(ours),
        "opps": float(opps),
        "contested": float(contested),
        "pickup": pickup_score,
        "bomb_risk": bomb_risk,
    }
    return score, components


def choose_action(
    state: TurnState,
    match_state: dict,
    deadline_ms: float | None = None,
) -> Action:
    """Choose a legal action with a conservative time cutoff."""
    budget_ms = MAX_DECISION_MS if deadline_ms is None else max(0.0, deadline_ms)
    deadline = time.monotonic() + (budget_ms / 1000.0)
    legal = list(state.board.legal_moves())
    if not legal:
        return move("N")

    bomb_action = choose_bomb_action(state)
    if bomb_action is not None:
        match_state["last_reason"] = "placed_bomb"
        return bomb_action

    belief = _opponent_locations(state, match_state)
    opponent_starts = [state.opp] if state.opp is not None else belief

    fallback = move(legal[0])
    best_action = fallback
    best_score = float("-inf")

    for direction in legal:
        if time.monotonic() >= deadline:
            break
        own_dest = state.board.simulate_move(direction)
        if own_dest is None:
            continue

        robust = float("inf")
        expected = 0.0
        total_weight = 0.0
        if not opponent_starts:
            score, _ = candidate_score(state, own_dest, None)
            robust = score
            expected = score
            total_weight = 1.0
        else:
            for opponent_start in opponent_starts:
                if own_dest == opponent_start:
                    # The occupied start square is not a legal destination.
                    robust = min(robust, -10_000.0)
                    expected -= 10_000.0 / len(opponent_starts)
                    total_weight += 1.0 / len(opponent_starts)
                    continue
                actions = _opponent_actions(state, opponent_start)
                if not actions:
                    # The opponent has no normal move at turn start.
                    robust = min(robust, 10_000.0)
                    expected += 10_000.0 / len(opponent_starts)
                    total_weight += 1.0 / len(opponent_starts)
                    continue
                belief_weight = 1.0 / len(opponent_starts)
                for opp_dest, action_weight in actions:
                    score = _joint_score(state, own_dest, opponent_start, opp_dest)
                    robust = min(robust, score)
                    weight = belief_weight * action_weight
                    expected += score * weight
                    total_weight += weight

        blended = 0.35 * robust + 0.65 * (expected / total_weight if total_weight else robust)
        if blended > best_score:
            best_score = blended
            best_action = move(direction)

    match_state["last_reason"] = "joint_spatial"
    match_state["last_score"] = round(best_score, 3)
    return best_action
