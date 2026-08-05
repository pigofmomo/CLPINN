# Aggregate results

This lightweight release contains only the compact tables needed to trace the
main conclusions:

- `main_results_summary_zh.md`: five-case, six-method aggregate summary;
- `active_search_replay_summary.csv`: active-search, coverage, and replay
  diagnostics;
- `finetune_summary.csv`: aggregate single-parameter adaptation results.

Raw runs, checkpoints, per-iteration traces, and large visualization products
are intentionally excluded. The formal statistics use the fixed seeds
`[0, 1, 2]`; negative and non-finite runs are not silently removed from the
underlying evidence.
