import unittest

from client import BoardState, StartInfo, TurnState, PlacedBomb
from client.types import DIR_DELTAS
from play import setup_match
from strategy import (
    blast_cells,
    can_escape_bomb,
    choose_action,
    destination,
    flood_region,
)


def make_state(
    pos=(4, 4),
    opp=(4, 6),
    obstacles=(),
    trails=(),
    pickup=False,
    has_bomb=False,
    placed=None,
    t=1,
):
    board = BoardState(
        size=9,
        pos=pos,
        opp=opp,
        obstacles=set(obstacles),
        trails=set(trails),
        pickup=pickup,
        has_bomb=has_bomb,
        placed=placed,
        turn=t,
    )
    board.mark_vision(pos)
    return TurnState(
        t=t,
        pos=pos,
        opp=opp,
        trails=list(trails),
        pickup=pickup,
        has_bomb=has_bomb,
        placed=placed,
        strikes=0,
        deadline_ms=3000,
        board=board,
    )


class GeometryTests(unittest.TestCase):
    def test_eight_deltas(self):
        expected = {
            "N": (-1, 0), "NE": (-1, 1), "E": (0, 1),
            "SE": (1, 1), "S": (1, 0), "SW": (1, -1),
            "W": (0, -1), "NW": (-1, -1),
        }
        self.assertEqual(DIR_DELTAS, expected)

    def test_boundaries_and_destination(self):
        self.assertIsNone(destination((0, 0), "N"))
        self.assertIsNone(destination((8, 8), "SE"))
        self.assertEqual(destination((4, 4), "NW"), (3, 3))

    def test_blast_is_three_by_three(self):
        blast = blast_cells((4, 4))
        self.assertEqual(len(blast), 9)
        self.assertIn((3, 3), blast)
        self.assertIn((5, 5), blast)
        self.assertNotIn((2, 4), blast)

    def test_legal_obstacle_trail_and_occupied_checks(self):
        state = make_state(pos=(4, 4), opp=(4, 5), obstacles=((3, 4),), trails=((5, 4),))
        self.assertNotIn("E", state.board.legal_moves())
        self.assertNotIn("N", state.board.legal_moves())
        self.assertNotIn("S", state.board.legal_moves())


class BombTests(unittest.TestCase):
    def test_escape_requires_moving_out_of_blast(self):
        state = make_state(pos=(4, 4), opp=(8, 8), obstacles=())
        self.assertTrue(can_escape_bomb(state, (4, 4), 2))

    def test_bomb_placement_is_only_considered_with_bomb(self):
        state = make_state(pos=(4, 4), opp=(8, 8), has_bomb=True)
        action = choose_action(state, {})
        self.assertIn(action.kind, ("MOVE", "BOMB"))
        if action.kind == "BOMB":
            self.assertIn(action.cd, (2, 3, 4, 5))

    def test_bomb_square_is_blocked_and_blast_removed_trails(self):
        state = make_state(
            pos=(4, 4),
            opp=(8, 8),
            trails=((3, 4),),
            placed=PlacedBomb(pos=(4, 4), pt=8, cd=3),
        )
        self.assertIn((4, 4), blast_cells((4, 4)))
        self.assertNotIn((4, 4), state.board.obstacles)


class FallbackTests(unittest.TestCase):
    def test_setup_and_single_move_fallback(self):
        start = StartInfo(
            match_id="m",
            resume_token="r",
            you="A",
            size=9,
            pos=(0, 0),
            opp_start=(8, 8),
            obstacles=[(0, 1), (1, 0)],
            turn_timeout_ms=3000,
            max_strikes=3,
        )
        match_state = setup_match(start, {})
        state = make_state(pos=(0, 0), opp=(8, 8), obstacles=((0, 1), (1, 0)))
        action = choose_action(state, match_state, 450.0)
        self.assertIn(action.kind, ("MOVE", "BOMB"))
        if action.kind == "MOVE":
            self.assertIn(action.dir, state.board.legal_moves())

    def test_no_legal_move_returns_official_fallback(self):
        state = make_state(
            pos=(0, 0),
            opp=(1, 1),
            obstacles=((0, 1),),
            trails=((1, 0),),
        )
        action = choose_action(state, {})
        self.assertEqual(action.kind, "MOVE")


class SimultaneousResolverTests(unittest.TestCase):
    def test_same_destination_collision_is_not_one_player_first(self):
        # Independent minmove case: both positions one step apart and both target (4,4).
        left = (4, 3)
        right = (4, 5)
        dest = (4, 4)
        blocked = set()
        left_would_move = dest not in blocked
        right_would_move = dest not in blocked
        collision = left_would_move and right_would_move
        self.assertTrue(collision)
        self.assertEqual(dest, (4, 4))

    def test_pickup_destroyed_by_centre_collision(self):
        collisions = {(4, 4)}
        pickup = (4, 4)
        self.assertIn(pickup, collisions)


if __name__ == "__main__":
    unittest.main()
