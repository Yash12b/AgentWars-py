"""Fast deterministic strategy for AgentWars Isolation Arena.

This module deliberately uses only the standard library and a single bounded
candidate evaluation path.  It does not call the network or an external model.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Iterable, Sequence

from client import (
    Action,
    BOMB_COUNTDOWNS,
    CENTRE,
    DIR_DELTAS,
    DIRECTIONS,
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
    elapsed = max(1, state.t - int(match_state.get("opp_last_seen_turn", state.t)))
    reachable: set[Coord] = {last}
    blocked = _blocked_for_position(state)
    blocked.discard(last)
    for _ in range(min(elapsed + 2, 6)):
        frontier: set[Coord] = set()
        for cur in reachable:
            for nxt in neighbours(cur):
                if nxt not in blocked:
                    frontier.add(nxt)
        reachable |= frontier
    reachable.discard(state.pos)
    return sorted(reachable)


def _opponent_actions(
    state: TurnState,
    opponent_pos: Coord,
    belief: Sequence[Coord],
) -> list[tuple[Coord, float]]:
    board = state.board
    blocked = set(board.obstacles) | set(board.trails)
    if state.placed is not None:
        blocked.add(state.placed.pos)
    blocked.discard(opponent_pos)
    blocked.add(state.pos)

    actions: list[tuple[Coord, float]] = []
    for nxt in neighbours(opponent_pos):
        if nxt in blocked:
            continue
        region = flood_region(nxt, blocked | {opponent_pos})
        mobility = len(region)
        actions.append((nxt, float(mobility)))

    if not actions:
        return [(opponent_pos, 1.0)]

    max_mobility = max(score for _, score in actions)
    weighted: list[tuple[Coord, float]] = []
    for pos, score in actions:
        weight = 0.25 + 0.75 * (score / max_mobility if max_mobility else 0.0)
        if pos == CENTRE and state.pickup:
            weight += 1.0
        weighted.append((pos, weight))

    if belief:
        scale = 1.0 / len(belief)
        return [(pos, weight * scale) for pos, weight in weighted]
    return weighted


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
    if state.placed is not None:
        blocked.discard(state.placed.pos)
    reachable = {
        cell
        for cell in neighbours(bomb_pos)
        if cell not in blocked
    }
    if not reachable:
        return False
    if reachable - blast:
        return True
    for _ in range(countdown):
        nxt: set[Coord] = set()
        for cur in reachable:
            for cell in neighbours(cur):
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
    deadline = time.monotonic() + ((deadline_ms or MAX_DECISION_MS) / 1000.0)
    legal = list(state.board.legal_moves())
    if not legal:
        return move("N")

    bomb_action = choose_bomb_action(state)
    if bomb_action is not None:
        match_state["last_reason"] = "placed_bomb"
        return bomb_action

    belief = _opponent_locations(state, match_state)
    opponent = state.opp if state.opp is not None else (
        belief[0] if len(belief) == 1 else None
    )

    fallback = move(legal[0])
    best_action = fallback
    best_score = float("-inf")

    for direction in legal:
        if time.monotonic() >= deadline:
            break
        own_dest = state.board.simulate_move(direction)
        if own_dest is None:
            continue

        if opponent is not None:
            opp_actions = _opponent_actions(state, opponent, belief)
        else:
            opp_actions = [(cell, 1.0) for cell in belief] if belief else [(None, 1.0)]

        robust = float("inf")
        expected = 0.0
        total_weight = 0.0
        for opp_dest, weight in opp_actions:
            if opp_dest is None:
                joint_own = own_dest
                joint_opp = opponent
                sim_blocked = set(state.board.obstacles) | set(state.board.trails)
            else:
                collision = own_dest == opp_dest
                if collision:
                    joint_own = state.pos
                    sim_blocked = set(state.board.obstacles) | set(state.board.trails)
                    sim_blocked.add(own_dest)
                    sim_blocked.add(state.pos)
                else:
                    joint_own = own_dest
                    sim_blocked = set(state.board.obstacles) | set(state.board.trails)
                    sim_blocked.add(state.pos)
                    sim_blocked.add(opp_dest)
                joint_opp = opp_dest
                # score function needs the official board but accepts a fixed blocked set.
                temporary_score = 0.0
                region = flood_region(joint_own, sim_blocked)
                mobility = len([
                    n for n in neighbours(joint_own)
                    if n not in sim_blocked
                ])
                own_area, opp_area, contested = voronoi(
                    joint_own,
                    joint_opp,
                    sim_blocked,
                )
                centre_distance = abs(joint_own[0] - 4) + abs(joint_own[1] - 4)
                pickup = 18.0 - 2.5 * centre_distance if state.pickup else 0.0
                if joint_own == CENTRE and state.pickup:
                    pickup += 100.0
                temporary_score = (
                    3.0 * len(region)
                    + 8.0 * mobility
                    + 2.0 * own_area
                    - 1.5 * opp_area
                    + 0.5 * contested
                    + pickup
                )
                robust = min(robust, temporary_score)
                expected += temporary_score * weight
                total_weight += weight

        if opp_actions and opp_actions[0][0] is None:
            score, _ = candidate_score(state, own_dest, opponent)
            robust = score
            expected = score
            total_weight = 1.0

        blended = 0.35 * robust + 0.65 * (expected / total_weight if total_weight else robust)
        if blended > best_score:
            best_score = blended
            best_action = move(direction)

    match_state["last_reason"] = "joint_spatial"
    match_state["last_score"] = round(best_score, 3)
    return best_action
