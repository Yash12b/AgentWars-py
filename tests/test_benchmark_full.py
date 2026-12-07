import unittest

from benchmark_full import OPPONENTS, _policy
from client import BoardState, TurnState


class BenchmarkPolicyTests(unittest.TestCase):
    def test_all_opponent_policies_return_legal_actions(self):
        pos = (4, 3)
        opp = (4, 5)
        board = BoardState.from_start(
            size=9,
            you="A",
            pos=pos,
            opp_start=opp,
            obstacles={(2, 2), (6, 6)},
        )
        state = TurnState(
            t=1,
            pos=pos,
            opp=opp,
            trails=[],
            pickup=True,
            has_bomb=False,
            placed=None,
            strikes=0,
            deadline_ms=3000,
            board=board,
        )
        legal = set(board.legal_moves())

        for name in OPPONENTS:
            with self.subTest(opponent=name):
                action = _policy(name, 1)(state, {}, {})
                self.assertEqual(action.kind, "MOVE")
                self.assertIn(action.dir, legal)


if __name__ == "__main__":
    unittest.main()
