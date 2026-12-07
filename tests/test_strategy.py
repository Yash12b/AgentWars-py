from time import monotonic
import unittest
from unittest.mock import patch

from client import BoardState, StartInfo, TurnState, PlacedBomb, move, place_bomb
from client.types import DIR_DELTAS
from play import on_turn, setup_match
from strategy import (
    blast_cells,
    can_escape_bomb,
    candidate_score,
    choose_action,
    choose_bomb_action,
    destination,
    flood_region,
    opponent_can_escape_bomb,
    _opponent_locations,
    _joint_score,
    _resolve_joint_moves,
    _second_ply_minimax,
    sync_known_events,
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

    def test_escape_must_remain_possible_until_detonation(self):
        open_cells = {(4, 4), (3, 3), (2, 2)}
        obstacles = {
            (r, c)
            for r in range(9)
            for c in range(9)
            if (r, c) not in open_cells
        }
        state = make_state(pos=(4, 4), opp=None, obstacles=obstacles)
        self.assertTrue(can_escape_bomb(state, (4, 4), 2))
        self.assertFalse(can_escape_bomb(state, (4, 4), 3))

    def test_bomb_placement_is_only_considered_with_bomb(self):
        state = make_state(pos=(4, 4), opp=(8, 8), has_bomb=True)
        action = choose_action(state, {})
        self.assertIn(action.kind, ("MOVE", "BOMB"))
        if action.kind == "BOMB":
            self.assertIn(action.cd, (2, 3, 4, 5))

    def test_bomb_is_not_used_when_visible_opponent_can_escape(self):
        state = make_state(pos=(4, 4), opp=(4, 3), has_bomb=True)
        self.assertIsNone(choose_bomb_action(state))

    def test_bomb_uses_shortest_fuse_that_traps_opponent_and_allows_own_escape(self):
        open_cells = {
            (4, 4),
            (4, 3),
            (3, 3),
            (3, 4),
            (3, 5),
            (4, 5),
            (4, 6),
        }
        obstacles = {
            (r, c)
            for r in range(9)
            for c in range(9)
            if (r, c) not in open_cells
        }
        state = make_state(
            pos=(4, 4),
            opp=(4, 3),
            obstacles=obstacles,
            has_bomb=True,
        )
        action = choose_bomb_action(state)
        self.assertIsNotNone(action)
        self.assertEqual((action.kind, action.cd), ("BOMB", 2))

    def test_bomb_is_not_needed_if_opponent_will_be_blocked_before_detonation(self):
        open_cells = {(4, 4), (4, 3), (3, 3), (4, 5), (4, 6)}
        obstacles = {
            (r, c)
            for r in range(9)
            for c in range(9)
            if (r, c) not in open_cells
        }
        state = make_state(
            pos=(4, 4),
            opp=(4, 3),
            obstacles=obstacles,
            has_bomb=True,
        )
        self.assertTrue(opponent_can_escape_bomb(state, (4, 4), 2))
        self.assertIsNone(choose_bomb_action(state))

    def test_bomb_can_clear_a_trail_choke_when_escape_is_safe(self):
        pos = (4, 3)
        pocket = {
            (4, 3), (3, 3), (5, 3), (4, 2), (3, 2), (5, 2),
            (2, 1), (2, 2), (6, 1), (6, 2), (3, 1), (5, 1),
        }
        open_room = {
            (row, col)
            for row in range(9)
            for col in range(5, 9)
        }
        obstacle_in_blast = (3, 4)
        trail_wall = {
            (row, 4)
            for row in range(9)
            if (row, 4) != obstacle_in_blast
        }
        obstacles = {
            (row, col)
            for row in range(9)
            for col in range(9)
            if (row, col) not in pocket | open_room | trail_wall
        }
        obstacles.add(obstacle_in_blast)
        state = make_state(
            pos=pos,
            opp=(8, 8),
            obstacles=obstacles,
            trails=trail_wall,
            has_bomb=True,
        )

        action = choose_bomb_action(state)

        self.assertEqual(action, place_bomb(2))
        self.assertIn(obstacle_in_blast, state.board.obstacles)

    def test_long_hidden_opponent_discounts_unvisited_region(self):
        state = make_state(pos=(4, 4), opp=None, t=6)

        recent_score, recent = candidate_score(state, (4, 3), None, unseen_turns=3)
        hidden_score, hidden = candidate_score(state, (4, 3), None, unseen_turns=4)

        self.assertGreater(recent["region"], hidden["region"])
        self.assertGreater(recent_score, hidden_score)

    def test_bomb_square_is_blocked_and_blast_removed_trails(self):
        state = make_state(
            pos=(4, 4),
            opp=(8, 8),
            trails=((3, 4),),
            placed=PlacedBomb(pos=(4, 4), pt=8, cd=3),
        )
        self.assertIn((4, 4), blast_cells((4, 4)))
        self.assertNotIn((4, 4), state.board.obstacles)


class LookaheadTests(unittest.TestCase):
    def test_second_ply_detects_forced_loss_when_only_opponent_can_move(self):
        own_pos = (0, 0)
        opponent_pos = (8, 8)
        only_opponent_move = (7, 8)
        obstacles = {
            (row, col)
            for row in range(9)
            for col in range(9)
            if (row, col) not in {own_pos, opponent_pos, only_opponent_move}
        }
        state = make_state(
            pos=own_pos,
            opp=opponent_pos,
            obstacles=obstacles,
        )
        blocked = obstacles | {own_pos, opponent_pos}

        score = _second_ply_minimax(
            state,
            own_pos,
            opponent_pos,
            blocked,
            monotonic() + 1.0,
        )

        self.assertEqual(score, -10_000.0)

    def test_visible_opponent_uses_bounded_two_ply_search(self):
        state = make_state(pos=(4, 4), opp=(4, 6))
        match_state = {}

        action = choose_action(state, match_state)

        self.assertIn(action.dir, state.board.legal_moves())
        self.assertEqual(match_state["last_reason"], "joint_two_ply")


class FallbackTests(unittest.TestCase):
    def test_missing_deadline_uses_capped_match_timeout(self):
        start = StartInfo(
            match_id="m",
            resume_token="r",
            you="A",
            size=9,
            pos=(0, 0),
            opp_start=(8, 8),
            obstacles=[],
            turn_timeout_ms=5000,
            max_strikes=3,
        )
        match_state = setup_match(start, {})
        self.assertEqual(match_state["turn_timeout_ms"], 3000)
        state = make_state(pos=(0, 0), opp=(8, 8))
        state.deadline_ms = 0
        expected = move(state.board.legal_moves()[0])
        with patch("play.choose_action", return_value=expected) as choose:
            action = on_turn(state, match_state, {})
        self.assertEqual(action, expected)
        self.assertEqual(choose.call_args.args[2], 450.0)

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

    def test_expired_budget_does_not_run_bomb_search(self):
        state = make_state(pos=(4, 4), opp=(4, 3), has_bomb=True)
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
        self.assertIn((4, 3), blocked)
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
        self.assertIn((3, 3), blocked)
        self.assertIn((3, 5), blocked)


class BombTimingTests(unittest.TestCase):
    def test_known_bomb_is_fatal_on_its_detonation_turn(self):
        state = make_state(
            pos=(4, 3),
            opp=(8, 8),
            placed=PlacedBomb(pos=(4, 4), pt=8, cd=3),
            t=11,
        )
        self.assertEqual(_joint_score(state, (3, 3), (8, 8), (7, 7)), -10_000.0)
        self.assertEqual(candidate_score(state, (3, 3), None)[0], -10_000.0)

    def test_known_bomb_is_not_fatal_before_its_detonation_turn(self):
        state = make_state(
            pos=(4, 3),
            opp=(8, 8),
            placed=PlacedBomb(pos=(4, 4), pt=8, cd=3),
            t=10,
        )
        self.assertGreater(_joint_score(state, (3, 3), (8, 8), (7, 7)), -10_000.0)

    def test_hidden_fuse_is_safe_on_first_turn_and_risky_from_second_turn(self):
        state = make_state(
            pos=(4, 3),
            opp=(8, 8),
            placed=PlacedBomb(pos=(4, 4), pt=8, cd=None),
            t=9,
        )
        safe_score = _joint_score(state, (3, 3), (8, 8), (7, 7))
        safe_candidate_score = candidate_score(state, (3, 3), None)[0]
        state.t = 10
        risky_score = _joint_score(state, (3, 3), (8, 8), (7, 7))
        risky_candidate_score = candidate_score(state, (3, 3), None)[0]
        self.assertGreater(safe_score, -10_000.0)
        self.assertGreater(risky_score, -10_000.0)
        self.assertLess(risky_score, safe_score)
        self.assertGreater(risky_candidate_score, -10_000.0)
        self.assertLess(risky_candidate_score, safe_candidate_score)

    def test_due_bomb_rewards_eliminating_only_the_opponent(self):
        state = make_state(
            pos=(4, 3),
            opp=(4, 6),
            placed=PlacedBomb(pos=(4, 4), pt=8, cd=2),
            t=10,
        )
        self.assertEqual(_joint_score(state, (4, 2), (4, 6), (4, 5)), 10_000.0)

    def test_due_bomb_draws_if_both_players_are_in_the_blast(self):
        state = make_state(
            pos=(4, 3),
            opp=(4, 6),
            placed=PlacedBomb(pos=(4, 4), pt=8, cd=2),
            t=10,
        )
        self.assertEqual(_joint_score(state, (3, 3), (4, 6), (4, 5)), 0.0)


class TerminalScoreTests(unittest.TestCase):
    def test_scoring_a_forced_win_above_territory_heuristics(self):
        state = make_state(pos=(4, 3), opp=(4, 5))
        opponent_neighbours = set(
            (4 + dr, 4 + dc) for dr, dc in DIR_DELTAS.values()
        )
        state.board.obstacles.update(
            cell for cell in opponent_neighbours
            if cell not in {state.pos, state.opp}
        )
        state.board.obstacles.discard((2, 2))
        self.assertEqual(_joint_score(state, (3, 2), state.opp, (4, 4)), 10_000.0)

    def test_scoring_a_forced_loss_below_territory_heuristics(self):
        state = make_state(pos=(4, 3), opp=(4, 5))
        own_neighbours = set(
            (4 + dr, 4 + dc) for dr, dc in DIR_DELTAS.values()
        )
        opponent_future_neighbours = set(
            (5 + dr, 6 + dc) for dr, dc in DIR_DELTAS.values()
        )
        state.board.obstacles.update(
            cell
            for cell in own_neighbours | opponent_future_neighbours
            if cell not in {state.pos, state.opp, (6, 7)}
        )
        self.assertEqual(_joint_score(state, (4, 4), state.opp, (5, 6)), -10_000.0)

    def test_scoring_a_mutual_block_as_draw(self):
        state = make_state(pos=(4, 3), opp=(4, 5))
        state.board.obstacles.update(
            cell
            for cell in (
                {(4 + dr, 3 + dc) for dr, dc in DIR_DELTAS.values()}
                | {(4 + dr, 5 + dc) for dr, dc in DIR_DELTAS.values()}
            )
            if cell not in {state.pos, state.opp}
        )
        self.assertEqual(_joint_score(state, (4, 4), state.opp, (4, 4)), 0.0)

    def test_centre_collision_does_not_value_the_destroyed_pickup(self):
        with_pickup = make_state(
            pos=(3, 4),
            opp=(5, 4),
            pickup=True,
        )
        without_pickup = make_state(pos=(3, 4), opp=(5, 4))
        score_with_pickup = _joint_score(
            with_pickup,
            (4, 4),
            with_pickup.opp,
            (4, 4),
        )
        score_without_pickup = _joint_score(
            without_pickup,
            (4, 4),
            without_pickup.opp,
            (4, 4),
        )
        self.assertEqual(score_with_pickup, score_without_pickup)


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

    def test_long_hidden_belief_excludes_disconnected_board_regions(self):
        state = make_state(pos=(0, 0), opp=None, t=20)
        state.board.opp_last_seen = (8, 0)
        state.board.obstacles.update((r, 1) for r in range(9))
        belief = _opponent_locations(
            state,
            {"opp_start": (8, 0), "opp_last_seen_turn": 0},
        )
        self.assertTrue(belief)
        self.assertNotIn((4, 4), belief)
        self.assertTrue(all(col == 0 for _, col in belief))

    def test_hidden_belief_cannot_pass_through_our_current_position(self):
        state = make_state(pos=(4, 4), opp=None, t=5)
        state.board.opp_last_seen = (4, 3)
        open_path = {(4, col) for col in range(3, 8)}
        state.board.obstacles.update(
            (r, c)
            for r in range(9)
            for c in range(9)
            if (r, c) not in open_path
        )
        belief = _opponent_locations(
            state,
            {"opp_start": (4, 3), "opp_last_seen_turn": 1},
        )
        self.assertNotIn((4, 7), belief)

    def test_known_blast_clears_stale_memory_outside_vision(self):
        state = make_state(pos=(0, 0), opp=None, t=9)
        stale = (7, 7)
        obstacle = (7, 8)
        state.board.trails.add(stale)
        state.board.trails.add(obstacle)
        state.board.obstacles.add(obstacle)
        sync_known_events(
            state,
            {"active_bomb": {"pos": (7, 7), "pt": 5}},
        )
        self.assertNotIn(stale, state.board.trails)
        self.assertIn(obstacle, state.board.obstacles)

    def test_globally_visible_pickup_clears_stale_center_trail(self):
        state = make_state(pos=(0, 0), opp=None, pickup=True)
        state.board.trails.add((4, 4))
        sync_known_events(state, {})
        self.assertNotIn((4, 4), state.board.trails)

if __name__ == "__main__":
    unittest.main()
