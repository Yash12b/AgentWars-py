# Benchmark Report

## Local seeded benchmark

Run with:

```bash
.venv/bin/python benchmark_local.py
```

## Actual results

- Sample: 200 seeded matches, 100 against random and 100 against a
  maximum-mobility greedy policy.
- Random-opponent benchmark: 92 wins, 6 losses, 2 draws (92.0% wins).
- Greedy-mobility benchmark: 80 wins, 11 losses, 9 draws (80.0% wins).
- Average turns survived: 19.1 against random; 23.2 against greedy.
- Illegal actions: 0 in 4,034 strategy decisions.
- Decision latency: median 2.828 ms, p95 12.665 ms, worst 18.717 ms.

These are local strategy-only simulations. They do not establish an official
server win rate and do not include bomb/pickup server state because that server
was not available to this workspace.
