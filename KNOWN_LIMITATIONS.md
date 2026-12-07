# Known Limitations

- Private team token and a practice/tournament WebSocket server were not
  available at implementation time unless supplied locally.
- The independent simulator is a focused test helper, not an organizer game
  engine and does not replace official server validation.
- Opponent countdown and placement ownership are not fully exposed in the
  starter datatypes; opponent-bomb uncertainty is conservative.
- Benchmarks are local and strategy-only until an official server is available.
