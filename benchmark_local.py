"""Seeded local strategy benchmark against random and mobility policies."""

from __future__ import annotations

import random
import time
from statistics import median

from client import BoardState, PlacedBomb, TurnState, move
from strategy import choose_action, flood_region, neighbours

STARTS = ((4, 2), (4, 6), (2, 4), (6, 4))
DIRS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")


def add_trail(pos, trails):
    trails.add(pos)


def legal_moves(pos, opp_pos, obstacles, trails):
    board = BoardState(
        size=9,
        pos=pos,
        opp=opp_pos,
        obstacles=set(obstacles),
        trails=set(trails),
    )
    return board.legal_moves()


def dest(pos, direction):
    drdc = {
        "N": (-1, 0), "NE": (-1, 1), "E": (0, 1), "SE": (1, 1),
        "S": (1, 0), "SW": (1, -1), "W": (0, -1), "NW": (-1, -1),
    }
    dr, dc = drdc[direction]
    nxt = (pos[0] + dr, pos[1] + dc)
    return nxt if 0 <= nxt[0] < 9 and 0 <= nxt[1] < 9 else None


def greedy_direction(pos, opp_pos, obstacles, trails, rng):
    board = BoardState(
        size=9,
        pos=pos,
        opp=opp_pos,
        obstacles=set(obstacles),
        trails=set(trails),
    )
    dirs = board.legal_moves()
    if not dirs:
        return None
    scored = []
    for direction in dirs:
        nxt = dest(pos, direction)
        blocked = set(obstacles) | set(trails) | {pos}
        region = flood_region(nxt, blocked)
        scored.append((len(region), rng.random(), direction))
    return max(scored)[2]


def make_state(pos, opp_pos, obstacles, trails, t):
    board = BoardState(
        size=9,
        pos=pos,
        opp=opp_pos,
        obstacles=set(obstacles),
        trails=set(trails),
        turn=t,
    )
    board.mark_vision(pos)
    return TurnState(
        t=t,
        pos=pos,
        opp=opp_pos,
        trails=list(trails),
        pickup=False,
        has_bomb=False,
        placed=None,
        strikes=0,
        deadline_ms=3000,
        board=board,
    )


def play_match(seed, opponent_name):
    rng = random.Random(seed)
    start_a = rng.choice(STARTS)
    start_b = rng.choice([p for p in STARTS if p != start_a])
    obstacles = set()
    while len(obstacles) < rng.randint(2, 6):
        candidate = (rng.randrange(9), rng.randrange(9))
        if candidate not in (start_a, start_b, (4, 4)):
            obstacles.add(candidate)
    pos_a, pos_b = start_a, start_b
    trails = set()
    wall_times = []
    illegal = 0

    for t in range(1, 81):
        if pos_a in trails or pos_b in trails:
            pass

        legal_a = legal_moves(pos_a, pos_b, obstacles, trails)
        legal_b = legal_moves(pos_b, pos_a, obstacles, trails)
        if not legal_a and not legal_b:
            return "draw", t, wall_times, illegal
        if not legal_a:
            return "loss", t, wall_times, illegal
        if not legal_b:
            return "win", t, wall_times, illegal

        state_a = make_state(pos_a, pos_b, obstacles, trails, t)
        start = time.perf_counter()
        action_a = choose_action(state_a, {"opp_start": pos_b, "opp_last_seen_turn": t}, 450.0)
        wall_times.append((time.perf_counter() - start) * 1000.0)
        dir_a = action_a.dir if action_a.kind == "MOVE" else rng.choice(legal_a)
        if dir_a not in legal_a:
            illegal += 1
            dir_a = legal_a[0]

        if opponent_name == "random":
            dir_b = rng.choice(legal_b)
        else:
            dir_b = greedy_direction(pos_b, pos_a, obstacles, trails, rng)
        if dir_b is None:
            dir_b = "N"
        if dir_b not in legal_b:
            illegal += 1
            dir_b = legal_b[0]

        dest_a = dest(pos_a, dir_a)
        dest_b = dest(pos_b, dir_b)
        collision = dest_a == dest_b
        if collision:
            trails.add(dest_a)
        else:
            add_trail(pos_a, trails)
            add_trail(pos_b, trails)
            pos_a = dest_a
            pos_b = dest_b

    return "draw", 80, wall_times, illegal


def percentile(values, pct):
    values = sorted(values)
    if not values:
        return 0.0
    return values[min(len(values) - 1, int(len(values) * pct))]


def main():
    counts = {"random": {"win": 0, "loss": 0, "draw": 0},
              "greedy": {"win": 0, "loss": 0, "draw": 0}}
    turns = {"random": [], "greedy": []}
    illegal = {"random": 0, "greedy": 0}
    timings = []

    for opponent in ("random", "greedy"):
        for seed in range(100):
            outcome, turn_count, wall_times, illegal_count = play_match(
                seed + (500 if opponent == "greedy" else 0),
                opponent,
            )
            counts[opponent][outcome] += 1
            turns[opponent].append(turn_count)
            illegal[opponent] += illegal_count
            timings.extend(wall_times)

    print("Seeded local self-play benchmark")
    print("matches=200; opponents=random 100, greedy-mobility 100")
    for opponent in ("random", "greedy"):
        c = counts[opponent]
        print(
            f"{opponent}: W={c['win']} L={c['loss']} D={c['draw']} "
            f"win_rate={c['win'] / 100:.1%} avg_turns={sum(turns[opponent])/100:.1f} "
            f"illegal={illegal[opponent]}"
        )
    print(
        "decision_ms"
        f" median={median(timings):.3f}"
        f" p95={percentile(timings, 0.95):.3f}"
        f" max={max(timings):.3f}"
        f" n={len(timings)}"
    )


if __name__ == "__main__":
    main()
