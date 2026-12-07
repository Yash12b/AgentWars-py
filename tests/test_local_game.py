import unittest

from client import CENTRE, DIR_DELTAS, move, place_bomb
from local_game import LocalGame, blast_cells


def fixed(direction):
    def policy(state, _match, _tournament):
        return move(direction)
    return policy


def wait_inside_blast(direction="N"):
    return fixed(direction)


class ObservationTests(unittest.TestCase):
    def test_hidden_opponent_and_trails_are_not_sent_to_agent(self):
        observed = []

        def capture(state, _match, _tournament):
            observed.append(state)
            return move(state.board.legal_moves()[0])

        game = LocalGame(
            positions=((2, 2), (6, 6)),
            policies=(capture, fixed("N")),
            seed=1,
        )
        hidden_trail = (6, 5)
        game.trails.add(hidden_trail)
        game.run(max_turns=1)
        state = observed[0]
        self.assertIsNone(state.opp)
        self.assertNotIn(hidden_trail, state.trails)
        self.assertNotIn(hidden_trail, state.raw["trails"])
        self.assertNotIn(hidden_trail, state.board.trails)

    def test_bomb_location_is_global_but_fuse_private(self):
        observed = {"A": None, "B": None}

        def owner(state, _match, _tournament):
            if state.t == 1:
                return place_bomb(3)
            observed["A"] = state
            return move("N")

        def opponent(state, _match, _tournament):
            if state.t == 2:
                observed["B"] = state
            return move(state.board.legal_moves()[0])

        game = LocalGame(
            positions=((4, 3), (4, 5)),
            policies=(owner, opponent),
            seed=2,
        )
        game.has_bomb["A"] = True
        game.run(max_turns=2)
        self.assertIsNotNone(observed["A"].placed)
        self.assertEqual(observed["A"].placed.pos, (4, 3))
        self.assertEqual(observed["A"].placed.cd, 3)
        self.assertEqual(observed["B"].placed.pos, (4, 3))
        self.assertIsNone(observed["B"].placed.cd)


class MovementTests(unittest.TestCase):
    def test_same_destination_keeps_both_players_and_blocks_destination(self):
        game = LocalGame(
            positions=((4, 3), (4, 5)),
            policies=(fixed("E"), fixed("W")),
            seed=3,
        )
        game.run(max_turns=1)
        self.assertEqual(game.positions["A"], (4, 3))
        self.assertEqual(game.positions["B"], (4, 5))
        self.assertIn((4, 4), game.trails)
        self.assertNotIn((4, 3), game.trails)
        self.assertNotIn((4, 5), game.trails)

    def test_successful_moves_leave_both_departure_trails(self):
        game = LocalGame(
            positions=((4, 3), (4, 5)),
            policies=(fixed("NW"), fixed("SE")),
            seed=4,
        )
        game.run(max_turns=1)
        self.assertEqual(game.positions["A"], (3, 2))
        self.assertEqual(game.positions["B"], (5, 6))
        self.assertIn((4, 3), game.trails)
        self.assertIn((4, 5), game.trails)

    def test_one_or_both_players_without_moves_end_before_actions(self):
        around_a = set()
        for dr, dc in DIR_DELTAS.values():
            around_a.add((4 + dr, 3 + dc))
        only_a_blocked = LocalGame(
            positions=((4, 3), (4, 5)),
            obstacles=around_a,
            policies=(fixed("N"), fixed("N")),
            seed=5,
        )
        result = only_a_blocked.run(max_turns=1)
        self.assertEqual((result.winner, result.reason, result.actions), ("B", "blocked", 0))

        around_b = {
            (4 + dr, 5 + dc)
            for dr, dc in DIR_DELTAS.values()
        }
        both = LocalGame(
            positions=((4, 3), (4, 5)),
            obstacles=around_a | around_b,
            policies=(fixed("N"), fixed("N")),
            seed=6,
        )
        result = both.run(max_turns=1)
        self.assertIsNone(result.winner)
        self.assertEqual(result.reason, "blocked_both")


class PickupTests(unittest.TestCase):
    def test_pickup_spawns_at_due_turn_and_clears_centre_trail(self):
        game = LocalGame(
            positions=((4, 2), (4, 6)),
            policies=(fixed("N"), fixed("N")),
            seed=7,
            pickup_turn=3,
        )
        game.trails.add(CENTRE)
        game._place_pickup_if_due(3)
        self.assertTrue(game.pickup_active)
        self.assertNotIn(CENTRE, game.trails)

    def test_pickup_waits_while_centre_occupied_and_expires_after_turn_12(self):
        game = LocalGame(
            positions=(CENTRE, (4, 6)),
            policies=(fixed("N"), fixed("N")),
            seed=8,
            pickup_turn=3,
        )
        game._place_pickup_if_due(3)
        self.assertFalse(game.pickup_active)
        self.assertFalse(game.pickup_expired)
        game._place_pickup_if_due(12)
        self.assertTrue(game.pickup_expired)

    def test_simultaneous_centre_collision_destroys_pickup(self):
        game = LocalGame(
            positions=((3, 4), (5, 4)),
            policies=(fixed("S"), fixed("N")),
            seed=9,
            pickup_turn=3,
        )
        game.pickup_active = True
        game.run(max_turns=1)
        self.assertFalse(game.pickup_active)
        self.assertTrue(game.pickup_expired)
        self.assertIn(CENTRE, game.trails)
        self.assertEqual(game.pickups, {"A": 0, "B": 0})

    def test_single_player_collects_pickup(self):
        game = LocalGame(
            positions=((3, 4), (7, 7)),
            policies=(fixed("S"), fixed("N")),
            seed=10,
            pickup_turn=3,
        )
        game.pickup_active = True
        game.run(max_turns=1)
        self.assertTrue(game.has_bomb["A"])
        self.assertFalse(game.pickup_active)
        game._place_pickup_if_due(4)
        self.assertFalse(game.pickup_active)
        self.assertEqual(game.pickups["A"], 1)

    def test_collected_bomb_is_usable_only_on_following_turn(self):
        seen_bomb = []

        def collector(state, _match, _tournament):
            seen_bomb.append((state.t, state.has_bomb))
            if state.t == 3:
                return move("S")
            return place_bomb(2)

        game = LocalGame(
            positions=((3, 4), (7, 7)),
            policies=(collector, fixed("N")),
            seed=15,
            pickup_turn=3,
        )
        game.run(max_turns=2, first_turn=3)
        self.assertEqual(seen_bomb, [(3, False), (4, True)])
        self.assertEqual(game.placements["A"], 1)
        self.assertEqual(game.bomb.placed_turn, 4)

    def test_pickup_does_not_spawn_on_fixed_center_obstacle(self):
        game = LocalGame(
            positions=((4, 2), (4, 6)),
            obstacles={CENTRE},
            policies=(fixed("N"), fixed("N")),
            seed=16,
            pickup_turn=3,
        )
        game._place_pickup_if_due(3)
        self.assertFalse(game.pickup_active)
        game._place_pickup_if_due(12)
        self.assertTrue(game.pickup_expired)


class BombTests(unittest.TestCase):
    def test_countdown_three_placed_turn_8_explodes_after_turn_11_movement(self):
        observed_turns = []

        def owner(state, _match, _tournament):
            observed_turns.append((state.t, state.placed is not None))
            if state.t == 8:
                return place_bomb(3)
            return move("E")

        game = LocalGame(
            positions=((4, 3), (8, 8)),
            policies=(owner, fixed("N")),
            seed=11,
            pickup_turn=12,
            first_turn=8,
        )
        game.has_bomb["A"] = True
        result = game.run(max_turns=4)
        self.assertEqual(
            observed_turns,
            [(8, False), (9, True), (10, True), (11, True)],
        )
        self.assertIsNone(game.bomb)
        self.assertNotIn((4, 3), game.trails)
        self.assertEqual(game.positions["A"], (4, 6))
        self.assertEqual(game.placements["A"], 1)
        self.assertEqual(result.turns, 11)

    def test_all_supported_countdowns_detonate_after_exact_movement_turns(self):
        for countdown in (2, 4, 5):
            with self.subTest(countdown=countdown):
                seen = []

                def owner(state, _match, _tournament):
                    seen.append((state.t, state.placed is not None))
                    return place_bomb(countdown) if state.t == 8 else move("E")

                game = LocalGame(
                    positions=((4, 3), (8, 8)),
                    policies=(owner, fixed("N")),
                    seed=17 + countdown,
                    pickup_turn=12,
                    first_turn=8,
                )
                game.has_bomb["A"] = True
                game.run(max_turns=countdown + 1)
                expected_last_turn = 8 + countdown
                self.assertEqual(seen[-1], (expected_last_turn, True))
                self.assertIsNone(game.bomb)

    def test_placement_turn_owner_stays_and_does_not_leave_trail(self):
        game = LocalGame(
            positions=((4, 3), (8, 8)),
            policies=(lambda *_: place_bomb(2), fixed("N")),
            seed=12,
        )
        game.has_bomb["A"] = True
        game.run(max_turns=1)
        self.assertEqual(game.positions["A"], (4, 3))
        self.assertNotIn((4, 3), game.trails)
        self.assertIsNotNone(game.bomb)
        self.assertEqual(game.bomb.due_turn, 3)

    def test_bomb_square_stays_blocked_after_owner_leaves(self):
        def owner(state, _match, _tournament):
            return place_bomb(3) if state.t == 1 else move("E")

        def opponent(state, _match, _tournament):
            return move("N") if state.t == 1 else move("S")

        game = LocalGame(
            positions=((4, 4), (3, 3)),
            policies=(owner, opponent),
            seed=24,
        )
        game.has_bomb["A"] = True
        game.run(max_turns=2)
        self.assertEqual(game.positions["A"], (4, 5))
        self.assertEqual(game.bomb.pos, (4, 4))
        self.assertNotIn((4, 4), game._legal_destinations("B"))

    def test_blast_clears_trails_but_preserves_fixed_obstacles(self):
        trail = (4, 4)
        obstacle = (3, 4)

        def place_now(state, _match, _tournament):
            return place_bomb(2) if state.t == 1 else move("N")

        game = LocalGame(
            positions=((4, 3), (8, 8)),
            obstacles={obstacle},
            policies=(place_now, fixed("N")),
            seed=13,
        )
        game.has_bomb["A"] = True
        game.trails.add(trail)
        game.run(max_turns=3)
        self.assertNotIn(trail, game.trails)
        self.assertIn(obstacle, game.obstacles)
        self.assertTrue(blast_cells((4, 3)).issuperset({trail, obstacle}))

    def test_blast_can_eliminate_both_players(self):
        def owner(state, _match, _tournament):
            if state.t == 1:
                return place_bomb(2)
            return move("E")

        game = LocalGame(
            positions=((4, 3), (4, 5)),
            policies=(owner, fixed("W")),
            seed=14,
        )
        game.has_bomb["A"] = True
        result = game.run(max_turns=3)
        self.assertIsNone(result.winner)
        self.assertEqual(result.reason, "double_blast")

    def test_blast_eliminates_only_player_who_fails_to_escape(self):
        def owner(state, _match, _tournament):
            if state.t == 1:
                return place_bomb(2)
            return move("E") if state.t == 2 else move("SE")

        def trapped_opponent(state, _match, _tournament):
            return move("N") if state.t == 1 else move("W")

        game = LocalGame(
            positions=((4, 3), (4, 5)),
            policies=(owner, trapped_opponent),
            seed=23,
        )
        game.has_bomb["A"] = True
        result = game.run(max_turns=3)
        self.assertEqual((result.winner, result.reason), ("A", "blast"))
        self.assertEqual(result.bomb_kills["A"], 1)


if __name__ == "__main__":
    unittest.main()
