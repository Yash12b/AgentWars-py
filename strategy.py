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
MAX_BELIEF_SCENARIOS = 12
UNVISITED_REGION_WEIGHT = 0.75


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


def _region_value(region: set[Coord], state: TurnState, unseen_turns: int) -> float:
    if state.opp is not None or unseen_turns < 4:
        return float(len(region))
    visited = len(region & state.board.visited_vision)
    unvisited = len(region) - visited
    return visited + UNVISITED_REGION_WEIGHT * unvisited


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
    blocked = _blocked_for_position(state) | {state.pos}
    blocked.discard(last)
    reachable: set[Coord] = {last}
    if elapsed > 10:
        reachable = flood_region(last, blocked, state.board.size)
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


def _belief_scenarios(belief: Sequence[Coord]) -> list[tuple[Coord, float]]:
    if len(belief) <= MAX_BELIEF_SCENARIOS:
        weight = 1.0 / len(belief) if belief else 0.0
        return [(cell, weight) for cell in belief]

    buckets: dict[tuple[int, int], list[Coord]] = {}
    for cell in belief:
        bucket = (cell[0] // 3, cell[1] // 3)
        buckets.setdefault(bucket, []).append(cell)

    scenarios = []
    total = len(belief)
    for cells in buckets.values():
        mean_r = sum(cell[0] for cell in cells) / len(cells)
        mean_c = sum(cell[1] for cell in cells) / len(cells)
        representative = min(
            cells,
            key=lambda cell: (abs(cell[0] - mean_r) + abs(cell[1] - mean_c), cell),
        )
        scenarios.append((representative, len(cells) / total))

    if len(scenarios) <= MAX_BELIEF_SCENARIOS:
        return scenarios

    scenarios.sort(key=lambda item: (-item[1], item[0]))
    selected = scenarios[:MAX_BELIEF_SCENARIOS]
    weight_total = sum(weight for _, weight in selected)
    return [(cell, weight / weight_total) for cell, weight in selected]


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
        blocked.update((state.pos, opponent_start))
        return state.pos, opponent_start, blocked

    blocked.add(state.pos)
    blocked.add(opponent_start)
    blocked.update((own_dest, opponent_dest))
    return own_dest, opponent_dest, blocked


def _bomb_detonation_probability(state: TurnState) -> float:
    """Estimate detonation chance, using a uniform prior over hidden live fuses."""
    if state.placed is None:
        return 0.0
    elapsed = state.t - state.placed.pt
    if state.placed.cd is not None:
        return 1.0 if elapsed >= state.placed.cd else 0.0
    if elapsed < 2:
        return 0.0
    possible_fuses = [
        countdown
        for countdown in (2, 3, 4, 5)
        if countdown >= elapsed
    ]
    return 1.0 / len(possible_fuses) if possible_fuses else 1.0


def _joint_score(
    state: TurnState,
    own_dest: Coord,
    opponent_start: Coord,
    opponent_dest: Coord,
    unseen_turns: int = 0,
) -> float:
    own_pos, opp_pos, blocked = _resolve_joint_moves(
        state,
        own_dest,
        opponent_start,
        opponent_dest,
    )

    detonation_probability = _bomb_detonation_probability(state)
    detonation_outcome: float | None = None
    if state.placed is not None and detonation_probability:
        blast = blast_cells(state.placed.pos)
        own_hit = own_pos in blast
        opponent_hit = opp_pos in blast
        if own_hit and opponent_hit:
            detonation_outcome = 0.0
        elif own_hit:
            detonation_outcome = -10_000.0
        elif opponent_hit:
            detonation_outcome = 10_000.0

    region = flood_region(own_pos, blocked - {own_pos}, state.board.size)
    mobility = sum(
        1 for cell in neighbours(own_pos, state.board.size)
        if cell not in blocked
    )
    opponent_mobility = sum(
        1 for cell in neighbours(opp_pos, state.board.size)
        if cell not in blocked
    )
    if mobility == 0:
        score = 0.0 if opponent_mobility == 0 else -10_000.0
    elif opponent_mobility == 0:
        score = 10_000.0
    else:
        ours, opps, contested = voronoi(own_pos, opp_pos, blocked)
        pickup_destroyed = (
            state.pickup and own_dest == opponent_dest == CENTRE
        )
        centre_distance = abs(own_pos[0] - 4) + abs(own_pos[1] - 4)
        pickup = (
            18.0 - 2.5 * centre_distance
            if state.pickup and not pickup_destroyed
            else 0.0
        )
        if own_pos == CENTRE and state.pickup and not pickup_destroyed:
            pickup += 100.0
        if state.placed is not None and own_pos in blast_cells(state.placed.pos):
            pickup -= 40.0

        score = (
            3.0 * _region_value(region, state, unseen_turns)
            + 8.0 * mobility
            + 2.0 * ours
            - 1.5 * opps
            + 0.5 * contested
            + pickup
        )

    if detonation_outcome is not None:
        score = (
            (1.0 - detonation_probability) * score
            + detonation_probability * detonation_outcome
        )
    return score


def _future_spatial_score(
    own_pos: Coord,
    opponent_pos: Coord,
    blocked: set[Coord],
    size: int,
) -> float:
    region = flood_region(own_pos, blocked - {own_pos}, size)
    mobility = sum(
        1 for cell in neighbours(own_pos, size)
        if cell not in blocked
    )
    opponent_mobility = sum(
        1 for cell in neighbours(opponent_pos, size)
        if cell not in blocked
    )
    if mobility == 0:
        return 0.0 if opponent_mobility == 0 else -10_000.0
    if opponent_mobility == 0:
        return 10_000.0
    ours, opps, contested = voronoi(own_pos, opponent_pos, blocked)
    return (
        3.0 * len(region)
        + 8.0 * mobility
        + 2.0 * ours
        - 1.5 * opps
        + 0.5 * contested
    )


def _second_ply_minimax(
    state: TurnState,
    own_pos: Coord,
    opponent_pos: Coord,
    blocked: set[Coord],
    deadline: float,
) -> float | None:
    """Score one further simultaneous movement turn with adversarial replies."""
    if time.monotonic() >= deadline:
        return None
    own_moves = [
        cell for cell in neighbours(own_pos, state.board.size)
        if cell not in blocked
    ]
    opponent_moves = [
        cell for cell in neighbours(opponent_pos, state.board.size)
        if cell not in blocked
    ]
    if not own_moves:
        return 0.0 if not opponent_moves else -10_000.0
    if not opponent_moves:
        return 10_000.0

    best_own = float("-inf")
    for own_dest in own_moves:
        worst_response = float("inf")
        for opponent_dest in opponent_moves:
            if time.monotonic() >= deadline:
                return None
            if own_dest == opponent_dest:
                next_own, next_opponent = own_pos, opponent_pos
                next_blocked = blocked | {own_dest, own_pos, opponent_pos}
            else:
                next_own, next_opponent = own_dest, opponent_dest
                next_blocked = blocked | {
                    own_pos, opponent_pos, own_dest, opponent_dest
                }
            score = _future_spatial_score(
                next_own,
                next_opponent,
                next_blocked,
                state.board.size,
            )
            worst_response = min(worst_response, score)
        best_own = max(best_own, worst_response)
    return best_own


def blast_cells(pos: Coord) -> set[Coord]:
    return {
        (r, c)
        for r in range(pos[0] - 1, pos[0] + 2)
        for c in range(pos[1] - 1, pos[1] + 2)
        if in_bounds((r, c))
    }


def sync_known_events(state: TurnState, match_state: dict) -> None:
    """Reconcile remembered dynamic cells with globally visible game events."""
    previous_bomb = match_state.get("active_bomb")
    current_bomb = state.placed
    if previous_bomb is not None and current_bomb is None:
        if state.t > previous_bomb["pt"]:
            state.board.trails.difference_update(blast_cells(previous_bomb["pos"]))
        match_state["active_bomb"] = None
    elif current_bomb is not None:
        match_state["active_bomb"] = {
            "pos": current_bomb.pos,
            "pt": current_bomb.pt,
        }

    if state.pickup:
        state.board.trails.discard(CENTRE)


def can_escape_bomb(
    state: TurnState,
    bomb_pos: Coord,
    countdown: int,
    deadline: float | None = None,
) -> bool | None:
    blast = blast_cells(bomb_pos)
    blocked = set(state.board.obstacles) | set(state.board.trails)
    blocked.add(bomb_pos)
    if state.opp is not None:
        blocked.add(state.opp)
    if state.placed is not None:
        blocked.add(state.placed.pos)
    paths: set[tuple[Coord, frozenset[Coord]]] = {
        (state.pos, frozenset({state.pos}))
    }
    for _ in range(countdown):
        next_paths: set[tuple[Coord, frozenset[Coord]]] = set()
        for current, departed in paths:
            if deadline is not None and time.monotonic() >= deadline:
                return None
            for nxt in neighbours(current, state.board.size):
                if nxt in blocked or nxt in departed:
                    continue
                next_paths.add((nxt, departed | {current}))
        paths = next_paths
        if not paths:
            return False
    return any(pos not in blast for pos, _ in paths)


def opponent_can_escape_bomb(
    state: TurnState,
    bomb_pos: Coord,
    countdown: int,
    deadline: float | None = None,
) -> bool | None:
    if state.opp is None:
        return True
    blast = blast_cells(bomb_pos)
    if state.opp not in blast:
        return True

    blocked = set(state.board.obstacles) | set(state.board.trails) | {bomb_pos, state.pos}
    if state.placed is not None:
        blocked.add(state.placed.pos)
    blocked.discard(state.opp)
    paths: set[tuple[Coord, frozenset[Coord]]] = {
        (state.opp, frozenset({state.opp}))
    }
    for _ in range(countdown):
        next_paths: set[tuple[Coord, frozenset[Coord]]] = set()
        for current, departed in paths:
            if deadline is not None and time.monotonic() >= deadline:
                return None
            for nxt in neighbours(current, state.board.size):
                if nxt in blocked or nxt in departed:
                    continue
                next_paths.add((nxt, departed | {current}))
        paths = next_paths
        if not paths:
            return True
    return any(pos not in blast for pos, _ in paths)


def choose_bomb_action(
    state: TurnState,
    deadline: float | None = None,
) -> Action | None:
    if not state.has_bomb or state.placed is not None:
        return None

    if state.opp is not None and state.opp in blast_cells(state.pos):
        for countdown in (2, 3, 4, 5):
            if deadline is not None and time.monotonic() >= deadline:
                return None
            own_can_escape = can_escape_bomb(
                state,
                state.pos,
                countdown,
                deadline,
            )
            if own_can_escape is None:
                return None
            if not own_can_escape:
                continue
            opponent_can_escape = opponent_can_escape_bomb(
                state,
                state.pos,
                countdown,
                deadline,
            )
            if opponent_can_escape is None:
                return None
            if not opponent_can_escape:
                return place_bomb(countdown)

    if deadline is not None and time.monotonic() >= deadline:
        return None
    obstacles = set(state.board.obstacles)
    trails = set(state.board.trails)
    blocked_now = obstacles | trails | {state.pos}
    if state.opp is not None:
        blocked_now.add(state.opp)

    current_pocket = flood_region(
        state.pos,
        blocked_now - {state.pos},
        state.board.size,
    )
    blast = blast_cells(state.pos)
    clearable_trails = blast & trails
    if len(current_pocket) <= 12 and len(clearable_trails) >= 2:
        after_blast_blocked = (blocked_now - clearable_trails) | {state.pos}
        expanded_pocket = flood_region(
            state.pos,
            after_blast_blocked - {state.pos},
            state.board.size,
        )
        if len(expanded_pocket) >= len(current_pocket) + 6:
            for countdown in (2, 3, 4):
                if deadline is not None and time.monotonic() >= deadline:
                    return None
                if can_escape_bomb(state, state.pos, countdown, deadline):
                    return place_bomb(countdown)
    return None


def candidate_score(
    state: TurnState,
    own_pos: Coord,
    opponent_pos: Coord | None,
    unseen_turns: int = 0,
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
            bomb_risk = -40.0

    score = (
        3.0 * _region_value(region, state, unseen_turns)
        + 8.0 * mobility
        + 2.0 * ours
        - 1.5 * opps
        + 0.5 * contested
        + pickup_score
        + bomb_risk
    )
    if (
        state.placed is not None
        and own_pos in blast_cells(state.placed.pos)
    ):
        probability = _bomb_detonation_probability(state)
        score = probability * -10_000.0 + (1.0 - probability) * score
    components = {
        "region": _region_value(region, state, unseen_turns),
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
    sync_known_events(state, match_state)
    budget_ms = MAX_DECISION_MS if deadline_ms is None else max(0.0, deadline_ms)
    deadline = time.monotonic() + (budget_ms / 1000.0)
    legal = list(state.board.legal_moves())
    if not legal:
        return move("N")

    fallback = move(legal[0])
    if time.monotonic() >= deadline:
        match_state["last_reason"] = "deadline_fallback"
        match_state["last_score"] = None
        return fallback

    bomb_action = choose_bomb_action(state, deadline)
    if bomb_action is not None:
        match_state["last_reason"] = "placed_bomb"
        return bomb_action

    belief = _opponent_locations(state, match_state)
    unseen_turns = (
        max(0, state.t - int(match_state.get("opp_last_seen_turn", 0)))
        if state.opp is None
        else 0
    )
    opponent_starts = (
        [(state.opp, 1.0)]
        if state.opp is not None
        else _belief_scenarios(belief)
    )
    opponent_models = []
    for opponent_start, belief_weight in opponent_starts:
        if time.monotonic() >= deadline:
            break
        opponent_models.append(
            (opponent_start, belief_weight, _opponent_actions(state, opponent_start))
        )

    if len(opponent_models) < len(opponent_starts):
        match_state["last_reason"] = "deadline_fallback"
        match_state["last_score"] = None
        return fallback

    best_action = fallback
    best_score = float("-inf")
    ranked_candidates: list[tuple[float, Direction, Coord]] = []

    for direction in legal:
        if time.monotonic() >= deadline:
            break
        own_dest = state.board.simulate_move(direction)
        if own_dest is None:
            continue

        robust = float("inf")
        expected = 0.0
        total_weight = 0.0
        complete = True
        if not opponent_starts:
            score, _ = candidate_score(state, own_dest, None, unseen_turns)
            robust = score
            expected = score
            total_weight = 1.0
        else:
            for opponent_start, belief_weight, actions in opponent_models:
                if time.monotonic() >= deadline:
                    complete = False
                    break
                if own_dest == opponent_start:
                    # The occupied start square is not a legal destination.
                    robust = min(robust, -10_000.0)
                    expected -= 10_000.0 * belief_weight
                    total_weight += belief_weight
                    continue
                if not actions:
                    # The opponent has no normal move at turn start.
                    robust = min(robust, 10_000.0)
                    expected += 10_000.0 * belief_weight
                    total_weight += belief_weight
                    continue
                for opp_dest, action_weight in actions:
                    if time.monotonic() >= deadline:
                        complete = False
                        break
                    score = _joint_score(
                        state,
                        own_dest,
                        opponent_start,
                        opp_dest,
                        unseen_turns,
                    )
                    robust = min(robust, score)
                    weight = belief_weight * action_weight
                    expected += score * weight
                    total_weight += weight
                if not complete:
                    break

        if not complete:
            break

        blended = 0.35 * robust + 0.65 * (expected / total_weight if total_weight else robust)
        ranked_candidates.append((blended, direction, own_dest))
        if blended > best_score:
            best_score = blended
            best_action = move(direction)

    refined_action = best_action
    refined_score = float("-inf")
    refinement_used = False
    refinement_complete = True
    if (
        state.opp is not None
        and not state.pickup
        and not state.has_bomb
        and state.placed is None
        and opponent_models
    ):
        opponent_start, _, opponent_actions = opponent_models[0]
        for first_score, direction, own_dest in sorted(
            ranked_candidates,
            key=lambda candidate: candidate[0],
            reverse=True,
        )[:3]:
            if time.monotonic() >= deadline:
                refinement_complete = False
                break
            second_expected = 0.0
            second_worst = float("inf")
            second_weight = 0.0
            complete = True
            for opponent_dest, action_weight in opponent_actions:
                own_next, opponent_next, blocked_next = _resolve_joint_moves(
                    state,
                    own_dest,
                    opponent_start,
                    opponent_dest,
                )
                continuation = _second_ply_minimax(
                    state,
                    own_next,
                    opponent_next,
                    blocked_next,
                    deadline,
                )
                if continuation is None:
                    complete = False
                    break
                second_expected += action_weight * continuation
                second_worst = min(second_worst, continuation)
                second_weight += action_weight
            if not complete or not second_weight:
                refinement_complete = False
                break
            second_score = (
                0.35 * second_worst
                + 0.65 * (second_expected / second_weight)
            )
            score = 0.65 * first_score + 0.35 * second_score
            if score > refined_score:
                refined_score = score
                refined_action = move(direction)
                refinement_used = True

    if not refinement_complete:
        refined_action = best_action
        refinement_used = False
    match_state["last_reason"] = (
        "joint_two_ply" if refinement_used else "joint_spatial"
    )
    match_state["last_score"] = round(
        refined_score if refinement_used else best_score,
        3,
    )
    return refined_action
