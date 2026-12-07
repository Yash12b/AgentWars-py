# Known Limitations

- No usable team token and live practice/tournament WebSocket endpoint were
  available for official-server verification.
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
- No practice or tournament WebSocket server was supplied or tested.
- The local benchmark reports latency for observation construction plus the
  policy callback, but not WebSocket or host event-loop overhead.
