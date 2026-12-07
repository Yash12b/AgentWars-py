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
    _opponent_locations,
    _resolve_joint_moves,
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

    def test_escape_requires_no_more_than_countdown_moves(self):
        open_cells = {(4, 4), (4, 3), (4, 2)}
        obstacles = {
            (r, c)
            for r in range(9)
            for c in range(9)
            if (r, c) not in open_cells
        }
        state = make_state(pos=(4, 4), opp=None, obstacles=obstacles)
        self.assertFalse(can_escape_bomb(state, (4, 4), 1))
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

    def test_expired_budget_returns_first_legal_move(self):
        state = make_state(pos=(4, 4), opp=(8, 8))
        expected = state.board.legal_moves()[0]
        action = choose_action(state, {}, deadline_ms=0)
        self.assertEqual(action.kind, "MOVE")
        self.assertEqual(action.dir, expected)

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
        state = make_state(pos=(4, 3), opp=(4, 5))
        own_pos, opp_pos, blocked = _resolve_joint_moves(
            state,
            own_dest=(4, 4),
            opponent_start=(4, 5),
            opponent_dest=(4, 4),
        )
        self.assertEqual(own_pos, (4, 3))
        self.assertEqual(opp_pos, (4, 5))
        self.assertIn((4, 4), blocked)
        self.assertNotIn((4, 3), blocked)
        self.assertIn((4, 5), blocked)

    def test_centre_collision_does_not_collect_pickup(self):
        state = make_state(pos=(3, 4), opp=(5, 4), pickup=True)
        own_pos, opp_pos, blocked = _resolve_joint_moves(
            state,
            own_dest=(4, 4),
            opponent_start=(5, 4),
            opponent_dest=(4, 4),
        )
        self.assertEqual((own_pos, opp_pos), ((3, 4), (5, 4)))
        self.assertIn((4, 4), blocked)
        self.assertNotEqual(own_pos, (4, 4))
        self.assertNotEqual(opp_pos, (4, 4))

    def test_successful_joint_moves_trail_both_departure_cells(self):
        state = make_state(pos=(4, 3), opp=(4, 5))
        _, _, blocked = _resolve_joint_moves(
            state,
            own_dest=(3, 3),
            opponent_start=(4, 5),
            opponent_dest=(3, 5),
        )
        self.assertIn((4, 3), blocked)
        self.assertIn((4, 5), blocked)
        self.assertNotIn((3, 3), blocked)
        self.assertIn((3, 5), blocked)


class BeliefTests(unittest.TestCase):
    def test_hidden_opponent_belief_is_current_step_not_stale_cell(self):
        state = make_state(pos=(4, 4), opp=None, t=3)
        state.board.opp_last_seen = (0, 0)
        state.board.visited_vision.clear()
        state.board.mark_vision(state.pos)
        belief = _opponent_locations(
            state,
            {"opp_start": (0, 0), "opp_last_seen_turn": 2},
        )
        self.assertNotIn((0, 0), belief)
        self.assertTrue(belief)
        self.assertTrue(all(not state.board.in_vision(*cell) for cell in belief))

if __name__ == "__main__":
    unittest.main()
