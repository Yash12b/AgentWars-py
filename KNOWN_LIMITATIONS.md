# Known Limitations

- The supplied mock WebSocket endpoint was tested through the SDK for one
  tournament match; it ended in a draw by no legal moves on turn 20. More
  matches are needed to measure performance or verify edge cases.
- `local_game.py` is an independent, test-only reconstruction of the participant
  guide, not the organizer's engine. The starter `client/types.py` bomb note
  says obstacles are destroyed, while the participant guide says they survive;
  this implementation follows the participant guide and needs official-server
  confirmation.
- The starter's `PlacedBomb` protocol exposes an optional countdown. The test
  harness enforces the guide's privacy rule by exposing it only to the owner.
- The expanded benchmark completed 100 matches per opponent (800 total) before
  the final terminal-scoring refinement. The final code has a separate
  10-match-per-opponent check (80 total); the attempted 1,000-game final run
  was stopped before completion. All results are preliminary and simulator-only.
- No organizer production server was tested.
- The local benchmark reports latency for observation construction plus the
  policy callback, but not WebSocket or host event-loop overhead.
