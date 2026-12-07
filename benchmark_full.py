"""Seeded full-rule local benchmark; results are not official server results."""

from __future__ import annotations

import argparse
import random
import subprocess
import statistics
import time
from collections import Counter, defaultdict
from typing import Any

from client import Action, BoardState, TurnState, move
from local_game import LocalGame
from play import on_match_end, on_turn, setup_match
from strategy import (
    _joint_score,
    _opponent_actions,
    can_escape_bomb,
    destination,
    flood_region,
    neighbours,
    voronoi,
)

OPPONENTS = (
    "random",
    "greedy",
    "territory",
    "survival",
    "aggressive",
    "bomb-seeking",
    "bomb-defensive",
    "adversarial",
)

START_PAIRS = (
    ((4, 3), (4, 5)),
    ((3, 4), (5, 4)),
    ((3, 3), (5, 5)),
    ((3, 5), (5, 3)),
)


def _candidate_metrics(state: TurnState, direction):
    dest = state.board.simulate_move(direction)
    if dest is None:
        return None
    blocked = set(state.board.obstacles) | set(state.board.trails) | {state.pos}
    if state.placed is not None:
        blocked.add(state.placed.pos)
    if state.opp is not None:
        blocked.add(state.opp)
    region = flood_region(dest, blocked, state.board.size)
    degree = sum(
        1 for cell in neighbours(dest, state.board.size)
        if cell not in blocked
    )
    second_degree = []
    for cell in neighbours(dest, state.board.size):
        if cell in blocked:
            continue
        second_degree.append(
            sum(
                1 for nxt in neighbours(cell, state.board.size)
                if nxt not in blocked and nxt != dest
            )
        )
    return dest, len(region), degree, min(second_degree, default=0), sum(second_degree)


def _policy(name: str, seed: int):
    rng = random.Random(seed)

    def choose(state: TurnState, _match: dict[str, Any], _tournament: dict[str, Any]) -> Action:
        legal = state.board.legal_moves()
        if not legal:
            return move("N")
        if name == "random":
            return move(rng.choice(legal))

        if name == "bomb-seeking" and state.pickup:
            return move(min(
                legal,
                key=lambda direction: (
                    abs(destination(state.pos, direction)[0] - 4)
                    + abs(destination(state.pos, direction)[1] - 4),
                    direction,
                ),
            ))

        if name == "bomb-defensive" and state.has_bomb and state.opp is not None:
            if (
                state.opp in {
                    (r, c)
                    for r in range(state.pos[0] - 1, state.pos[0] + 2)
                    for c in range(state.pos[1] - 1, state.pos[1] + 2)
                }
                and can_escape_bomb(state, state.pos, 3)
            ):
                from client import place_bomb
                return place_bomb(3)

        scored = []
        blocked = set(state.board.obstacles) | set(state.board.trails) | {state.pos}
        if state.placed is not None:
            blocked.add(state.placed.pos)
        if state.opp is not None:
            blocked.add(state.opp)
        for direction in legal:
            metrics = _candidate_metrics(state, direction)
            if metrics is None:
                continue
            dest, area, degree, minimum_next, sum_next = metrics
            score = 3.0 * area + 6.0 * degree
            if name == "survival":
                score += 12.0 * minimum_next + 2.0 * sum_next
            elif name == "territory":
                if state.opp is not None:
                    ours, theirs, contested = voronoi(
                        dest,
                        state.opp,
                        blocked | {dest, state.opp},
                    )
                    score += 2.0 * ours - theirs + 0.5 * contested
                score += 2.0 * (abs(dest[0] - 4) + abs(dest[1] - 4))
            elif name == "aggressive":
                if state.opp is not None:
                    distance = max(abs(dest[0] - state.opp[0]), abs(dest[1] - state.opp[1]))
                    score -= 15.0 * distance
                    if distance == 1:
                        score += 30.0
                    opponent_blocked = blocked | {dest, state.opp}
                    opponent_exits = sum(
                        1 for cell in neighbours(state.opp, state.board.size)
                        if cell not in opponent_blocked
                    )
                    score += 6.0 * (8 - opponent_exits)
            elif name == "bomb-seeking":
                score += 0.1 * (8 - abs(dest[0] - 4) - abs(dest[1] - 4))
            elif name == "bomb-defensive":
                if state.placed is not None:
                    blast = {
                        (r, c)
                        for r in range(state.placed.pos[0] - 1, state.placed.pos[0] + 2)
                        for c in range(state.placed.pos[1] - 1, state.placed.pos[1] + 2)
                    }
                    score += -500.0 if dest in blast else 30.0
            elif name == "adversarial" and state.opp is not None:
                opp_actions = _opponent_actions(state, state.opp)
                if opp_actions:
                    score += 0.5 * min(
                        _joint_score(state, dest, state.opp, opp_dest)
                        for opp_dest, _ in opp_actions
                    )
            scored.append((score, rng.random(), direction))
        if not scored:
            return move(legal[0])
        return move(max(scored)[2])

    return choose


def _make_board(seed: int):
    rng = random.Random(seed)
    first, second = rng.choice(START_PAIRS)
    if rng.randrange(2):
        first, second = second, first
    count = rng.randint(2, 6)
    obstacles = set()
    while len(obstacles) < count:
        cell = (rng.randrange(9), rng.randrange(9))
        if cell not in {first, second, (4, 4)}:
            obstacles.add(cell)
    return (first, second), obstacles


def percentile(values, proportion):
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(proportion * len(ordered)))]


def _load_saved_strategy():
    source = subprocess.run(
        ["git", "show", "10383e7d1b4a93788f35f087454ceb47e407b5fc:strategy.py"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    namespace = {"__name__": "saved_v1_strategy"}
    exec(compile(source, "saved_v1_strategy.py", "exec"), namespace)
    return namespace["choose_action"]


def _saved_v1_callback(choose_action):
    def callback(state, match_state, _tournament_state):
        if state.opp is not None:
            match_state["opp_last_seen_turn"] = state.t
        cutoff_ms = max(100.0, min(450.0, state.deadline_ms - 200.0))
        try:
            return choose_action(state, match_state, cutoff_ms)
        except Exception:
            legal = state.board.legal_moves()
            return move(legal[0] if legal else "N")
    return callback


def worst_case_latency(repeats: int = 50):
    pos = (4, 4)
    obstacles = {(1, 1), (7, 7)}
    board = BoardState.from_start(
        size=9,
        you="A",
        pos=pos,
        opp_start=(0, 0),
        obstacles=obstacles,
    )
    samples = []
    for turn in range(repeats):
        state = TurnState(
            t=40,
            pos=pos,
            opp=None,
            trails=[],
            pickup=False,
            has_bomb=False,
            placed=None,
            strikes=0,
            deadline_ms=3000,
            board=board,
        )
        started = time.perf_counter()
        on_turn(
            state,
            {"opp_start": (0, 0), "opp_last_seen_turn": 1},
            {},
        )
        samples.append((time.perf_counter() - started) * 1000)
    return samples


def run_benchmark(
    matches_per_opponent: int,
    agent_version: str = "current",
    opponents: tuple[str, ...] = OPPONENTS,
):
    agent_callback = on_turn
    if agent_version == "version1":
        agent_callback = _saved_v1_callback(_load_saved_strategy())
    results = {}
    for opponent_name in opponents:
        outcomes = Counter()
        reasons = Counter()
        lengths = []
        latencies = []
        agent_strikes = 0
        agent_timeouts = 0
        collected = placed = kills = self_kills = 0
        decisions = 0

        for idx in range(matches_per_opponent):
            seed = 120_000 + OPPONENTS.index(opponent_name) * 50_000 + idx
            starts, obstacles = _make_board(seed)
            agent_seat = "A" if idx % 2 == 0 else "B"
            opponent = _policy(opponent_name, seed + 991)
            if agent_seat == "A":
                policies = (agent_callback, opponent)
                setups = (setup_match, None)
                endings = (on_match_end, None)
            else:
                policies = (opponent, agent_callback)
                setups = (None, setup_match)
                endings = (None, on_match_end)

            game = LocalGame(
                positions=starts,
                obstacles=obstacles,
                policies=policies,
                setups=setups,
                on_ends=endings,
                seed=seed,
            )
            result = game.run(max_turns=100)
            outcome = "draw" if result.winner is None else (
                "win" if result.winner == agent_seat else "loss"
            )
            outcomes[outcome] += 1
            reasons[result.reason] += 1
            lengths.append(result.turns)
            seat_times = result.decision_ms[agent_seat]
            latencies.extend(seat_times)
            agent_strikes += result.strikes[agent_seat]
            agent_timeouts += result.timeouts[agent_seat]
            collected += result.pickups[agent_seat]
            placed += result.placements[agent_seat]
            kills += result.bomb_kills[agent_seat]
            self_kills += result.self_eliminations[agent_seat]
            decisions += len(seat_times)

        results[opponent_name] = {
            "outcomes": outcomes,
            "reasons": reasons,
            "avg_turns": statistics.mean(lengths) if lengths else 0.0,
            "latencies": latencies,
            "strikes": agent_strikes,
            "timeouts": agent_timeouts,
            "pickups": collected,
            "placements": placed,
            "kills": kills,
            "self_kills": self_kills,
            "decisions": decisions,
        }
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--matches", type=int, default=100)
    parser.add_argument(
        "--agent-version",
        choices=("current", "version1"),
        default="current",
    )
    parser.add_argument(
        "--opponents",
        default=",".join(OPPONENTS),
        help="Comma-separated subset of the listed opponent policies",
    )
    args = parser.parse_args()
    opponents = tuple(name.strip() for name in args.opponents.split(",") if name.strip())
    unknown = set(opponents) - set(OPPONENTS)
    if not opponents or unknown:
        parser.error(f"unknown or empty opponent list: {sorted(unknown)}")
    results = run_benchmark(max(1, args.matches), args.agent_version, opponents)
    print(
        f"Full-rule local simulator benchmark ({args.agent_version}): {args.matches} games/opponent "
        f"({args.matches * len(opponents)} total)"
    )
    for opponent_name, result in results.items():
        outcomes = result["outcomes"]
        n = args.matches
        latencies = result["latencies"]
        print(
            f"{opponent_name}: W={outcomes['win']} L={outcomes['loss']} "
            f"D={outcomes['draw']} win_rate={outcomes['win']/n:.1%} "
            f"avg_turns={result['avg_turns']:.1f} "
            f"illegal={result['strikes']} timeouts={result['timeouts']} "
            f"pickups={result['pickups']} placements={result['placements']} "
            f"bomb_kills={result['kills']} self_elims={result['self_kills']} "
            f"latency_ms_med={statistics.median(latencies) if latencies else 0:.3f} "
            f"p95={percentile(latencies, .95):.3f} "
            f"p99={percentile(latencies, .99):.3f} "
            f"max={max(latencies, default=0):.3f} n={result['decisions']}"
        )
        print(f"  end_reasons={dict(result['reasons'])}")
    worst = worst_case_latency()
    print(
        f"synthetic_hidden_belief_worst_case: n={len(worst)} "
        f"median={statistics.median(worst):.3f} "
        f"p95={percentile(worst, .95):.3f} "
        f"p99={percentile(worst, .99):.3f} max={max(worst):.3f} ms"
    )


if __name__ == "__main__":
    main()
