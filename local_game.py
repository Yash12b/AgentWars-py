"""Test-only Isolation Arena simulator with player-local observations.

This is an experimental validation harness, not a replacement for the official
server. Rules follow the participant guide; the harness never exposes hidden
opponent positions or trails to an agent callback.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from client import (
    BOARD_SIZE,
    CENTRE,
    DIR_DELTAS,
    Action,
    BoardState,
    EndInfo,
    PlacedBomb,
    Seat,
    StartInfo,
    TurnState,
)

Policy = Callable[[TurnState, dict[str, Any], dict[str, Any]], Action]
Setup = Callable[[StartInfo, dict[str, Any]], dict[str, Any]]
OnEnd = Callable[[EndInfo, dict[str, Any], dict[str, Any]], None]


@dataclass(slots=True)
class Bomb:
    owner: Seat
    pos: tuple[int, int]
    placed_turn: int
    countdown: int
    due_turn: int


@dataclass(slots=True)
class GameResult:
    winner: Seat | None
    reason: str
    turns: int
    strikes: dict[Seat, int]
    pickups: dict[Seat, int]
    placements: dict[Seat, int]
    bomb_kills: dict[Seat, int]
    self_eliminations: dict[Seat, int]
    actions: int
    decision_ms: dict[Seat, list[float]]
    timeouts: dict[Seat, int]


@dataclass(slots=True)
class Player:
    seat: Seat
    pos: tuple[int, int]
    opponent_start: tuple[int, int]
    obstacles: set[tuple[int, int]]
    policy: Policy
    setup: Setup | None = None
    on_end: OnEnd | None = None
    board: BoardState = field(init=False)
    match_state: dict[str, Any] = field(init=False)
    tournament_state: dict[str, Any] = field(default_factory=lambda: {
        "matches": 0,
        "wins": 0,
        "draws": 0,
        "losses": 0,
    })
    strikes: int = 0

    def __post_init__(self) -> None:
        self.board = BoardState.from_start(
            size=BOARD_SIZE,
            you=self.seat,
            pos=self.pos,
            opp_start=self.opponent_start,
            obstacles=self.obstacles,
        )
        self.match_state = {}
        if self.setup is not None:
            self.match_state = self.setup(
                StartInfo(
                    match_id="local-match",
                    resume_token="",
                    you=self.seat,
                    size=BOARD_SIZE,
                    pos=self.pos,
                    opp_start=self.opponent_start,
                    obstacles=sorted(self.obstacles),
                    turn_timeout_ms=3000,
                    max_strikes=3,
                ),
                self.tournament_state,
            )


def neighbours(pos: tuple[int, int]) -> list[tuple[int, int]]:
    r, c = pos
    return [
        (r + dr, c + dc)
        for dr, dc in DIR_DELTAS.values()
        if 0 <= r + dr < BOARD_SIZE and 0 <= c + dc < BOARD_SIZE
    ]


def blast_cells(pos: tuple[int, int]) -> set[tuple[int, int]]:
    return {
        (r, c)
        for r in range(pos[0] - 1, pos[0] + 2)
        for c in range(pos[1] - 1, pos[1] + 2)
        if 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE
    }


class LocalGame:
    """Run two policies against the same hidden-information game state."""

    def __init__(
        self,
        *,
        positions: tuple[tuple[int, int], tuple[int, int]] = ((4, 3), (4, 5)),
        obstacles: set[tuple[int, int]] | None = None,
        policies: tuple[Policy, Policy],
        setups: tuple[Setup | None, Setup | None] = (None, None),
        on_ends: tuple[OnEnd | None, OnEnd | None] = (None, None),
        seed: int = 0,
        pickup_turn: int | None = None,
        first_turn: int = 1,
    ) -> None:
        self.rng = random.Random(seed)
        self.obstacles = set(obstacles or ())
        if pickup_turn is None:
            pickup_turn = self.rng.randint(3, 12)
        if not 3 <= pickup_turn <= 12:
            raise ValueError("pickup_turn must be between 3 and 12")
        self.pickup_turn = pickup_turn
        self.first_turn = first_turn
        self.pickup_active = False
        self.pickup_expired = False
        self.has_bomb: dict[Seat, bool] = {"A": False, "B": False}
        self.positions: dict[Seat, tuple[int, int]] = {
            "A": positions[0],
            "B": positions[1],
        }
        self.players: dict[Seat, Player] = {
            "A": Player(
                "A",
                positions[0],
                positions[1],
                self.obstacles,
                policies[0],
                setups[0],
                on_ends[0],
            ),
            "B": Player(
                "B",
                positions[1],
                positions[0],
                self.obstacles,
                policies[1],
                setups[1],
                on_ends[1],
            ),
        }
        self.trails: set[tuple[int, int]] = set()
        self.bomb: Bomb | None = None
        self.eliminated: set[Seat] = set()
        self.strikes = {"A": 0, "B": 0}
        self.pickups = {"A": 0, "B": 0}
        self.placements = {"A": 0, "B": 0}
        self.bomb_kills = {"A": 0, "B": 0}
        self.self_eliminations = {"A": 0, "B": 0}
        self.actions = 0
        self.decision_ms: dict[Seat, list[float]] = {"A": [], "B": []}
        self.timeouts = {"A": 0, "B": 0}

    def _legal_destinations(self, seat: Seat) -> list[tuple[int, int]]:
        pos = self.positions[seat]
        other = "B" if seat == "A" else "A"
        blocked = self.obstacles | self.trails | {self.positions[other]}
        if self.bomb is not None:
            blocked.add(self.bomb.pos)
        return [cell for cell in neighbours(pos) if cell not in blocked]

    def _place_pickup_if_due(self, turn: int) -> None:
        if self.pickup_active or self.pickup_expired or turn < self.pickup_turn:
            return
        centre_occupied = (
            CENTRE in self.positions.values()
            or CENTRE in self.obstacles
            or (self.bomb is not None and self.bomb.pos == CENTRE)
        )
        if centre_occupied:
            if turn >= 12:
                self.pickup_expired = True
            return
        self.trails.discard(CENTRE)
        self.pickup_active = True

    def _observation(self, seat: Seat, turn: int) -> TurnState:
        player = self.players[seat]
        pos = self.positions[seat]
        other: Seat = "B" if seat == "A" else "A"
        opp_pos = self.positions[other]
        visible = lambda cell: abs(cell[0] - pos[0]) <= 2 and abs(cell[1] - pos[1]) <= 2
        visible_trails = sorted(cell for cell in self.trails if visible(cell))
        observed_opp = opp_pos if visible(opp_pos) else None
        placed = None
        if self.bomb is not None:
            placed = PlacedBomb(
                pos=self.bomb.pos,
                pt=self.bomb.placed_turn,
                cd=self.bomb.countdown if self.bomb.owner == seat else None,
            )
        player.board.update_from_turn(
            t=turn,
            pos=pos,
            opp=observed_opp,
            trails=visible_trails,
            pickup=self.pickup_active,
            has_bomb=self.has_bomb[seat],
            placed=placed,
            strikes=player.strikes,
        )
        return TurnState(
            t=turn,
            pos=pos,
            opp=observed_opp,
            trails=visible_trails,
            pickup=self.pickup_active,
            has_bomb=self.has_bomb[seat],
            placed=placed,
            strikes=player.strikes,
            deadline_ms=3000,
            board=player.board,
            raw={
                "t": turn,
                "pos": pos,
                "opp": observed_opp,
                "trails": visible_trails,
                "pickup": self.pickup_active,
                "hasBomb": self.has_bomb[seat],
                "placed": None if placed is None else {
                    "pos": placed.pos,
                    "pt": placed.pt,
                    "cd": placed.cd,
                },
            },
        )

    def _resolve_action(self, seat: Seat, action: Action) -> tuple[str, Any]:
        if action.kind == "BOMB":
            if not self.has_bomb[seat] or action.cd not in (2, 3, 4, 5):
                self._strike(seat)
                return ("invalid", None)
            return ("bomb", action.cd)
        if action.kind != "MOVE" or action.dir not in DIR_DELTAS:
            self._strike(seat)
            return ("invalid", None)
        dr, dc = DIR_DELTAS[action.dir]
        pos = self.positions[seat]
        dest = (pos[0] + dr, pos[1] + dc)
        if dest not in self._legal_destinations(seat):
            self._strike(seat)
            return ("invalid", None)
        return ("move", dest)

    def _strike(self, seat: Seat) -> None:
        self.strikes[seat] += 1
        self.players[seat].strikes = self.strikes[seat]

    def _end(self, winner: Seat | None, reason: str, turn: int) -> GameResult:
        result = GameResult(
            winner=winner,
            reason=reason,
            turns=turn,
            strikes=dict(self.strikes),
            pickups=dict(self.pickups),
            placements=dict(self.placements),
            bomb_kills=dict(self.bomb_kills),
            self_eliminations=dict(self.self_eliminations),
            actions=self.actions,
            decision_ms={seat: list(values) for seat, values in self.decision_ms.items()},
            timeouts=dict(self.timeouts),
        )
        for seat, player in self.players.items():
            if player.on_end is not None:
                player.on_end(
                    EndInfo(winner=winner, reason=reason, t=turn, you=seat),
                    player.match_state,
                    player.tournament_state,
                )
        return result

    def run(self, max_turns: int = 100, first_turn: int | None = None) -> GameResult:
        start_turn = self.first_turn if first_turn is None else first_turn
        for turn in range(start_turn, start_turn + max_turns):
            self._place_pickup_if_due(turn)

            can_move = {
                seat: bool(self._legal_destinations(seat))
                for seat in ("A", "B")
            }
            if not can_move["A"] and not can_move["B"]:
                return self._end(None, "blocked_both", turn)
            if not can_move["A"]:
                return self._end("B", "blocked", turn)
            if not can_move["B"]:
                return self._end("A", "blocked", turn)

            states = {}
            observation_ms = {}
            for seat in ("A", "B"):
                observation_start = time.perf_counter()
                states[seat] = self._observation(seat, turn)
                observation_ms[seat] = (time.perf_counter() - observation_start) * 1000.0
            raw_actions = {}
            for seat in ("A", "B"):
                started = time.perf_counter()
                raw_actions[seat] = self.players[seat].policy(
                    states[seat],
                    self.players[seat].match_state,
                    self.players[seat].tournament_state,
                )
                elapsed_ms = (
                    observation_ms[seat] + (time.perf_counter() - started) * 1000.0
                )
                self.decision_ms[seat].append(elapsed_ms)
                if elapsed_ms > 3000.0:
                    self.timeouts[seat] += 1
            resolved = {
                seat: self._resolve_action(seat, raw_actions[seat])
                for seat in ("A", "B")
            }
            self.actions += 2
            if any(self.strikes[seat] >= 3 for seat in ("A", "B")):
                losing = next(seat for seat in ("A", "B") if self.strikes[seat] >= 3)
                return self._end("B" if losing == "A" else "A", "strikes", turn)

            moving = {
                seat: dest
                for seat, (kind, dest) in resolved.items()
                if kind == "move"
            }
            if (
                "A" in moving
                and "B" in moving
                and moving["A"] == moving["B"]
            ):
                collision_cell = moving["A"]
                self.trails.add(collision_cell)
                if collision_cell == CENTRE and self.pickup_active:
                    self.pickup_active = False
                    self.pickup_expired = True
            else:
                for seat, dest in moving.items():
                    self.trails.add(self.positions[seat])
                    self.positions[seat] = dest

                if self.pickup_active:
                    collectors = [
                        seat for seat in moving
                        if self.positions[seat] == CENTRE
                    ]
                    if len(collectors) == 1:
                        collector = collectors[0]
                        self.has_bomb[collector] = True
                        self.pickups[collector] += 1
                        self.pickup_active = False
                        self.pickup_expired = True

            new_bomb: Bomb | None = None
            for seat, (kind, countdown) in resolved.items():
                if kind == "bomb":
                    self.has_bomb[seat] = False
                    self.placements[seat] += 1
                    new_bomb = Bomb(
                        owner=seat,
                        pos=self.positions[seat],
                        placed_turn=turn,
                        countdown=int(countdown),
                        due_turn=turn + int(countdown),
                    )

            if new_bomb is not None:
                if self.bomb is not None:
                    raise AssertionError("Only one bomb may be active")
                self.bomb = new_bomb

            if self.bomb is not None and self.bomb.placed_turn < turn and self.bomb.due_turn <= turn:
                blast = blast_cells(self.bomb.pos)
                self.trails.difference_update(blast)
                affected = [
                    seat for seat in ("A", "B")
                    if self.positions[seat] in blast
                ]
                owner = self.bomb.owner
                self.bomb = None
                self.eliminated.update(affected)
                for seat in affected:
                    if seat == owner:
                        self.self_eliminations[seat] += 1
                    else:
                        self.bomb_kills[owner] += 1
                if len(affected) == 2:
                    return self._end(None, "double_blast", turn)
                if len(affected) == 1:
                    return self._end("B" if affected[0] == "A" else "A", "blast", turn)

        return self._end(None, "turn_limit", start_turn + max_turns - 1)


def legal_random(state: TurnState, _match: dict[str, Any], _tournament: dict[str, Any]) -> Action:
    legal = state.board.legal_moves()
    if not legal:
        return Action(kind="MOVE", dir="N")
    return Action(kind="MOVE", dir=legal[0])
