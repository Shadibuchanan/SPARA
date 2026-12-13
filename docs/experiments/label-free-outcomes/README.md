# Label-free rounds and labelled comparisons: per-map outcomes

Compact records behind the label-free results in `docs/DETOUR_SCALING_SPEC.md`: the start
model, the three label-free rounds, and the models trained with route labels. The full run
folders are on PACE scratch and are not in git.

- `outcomes.jsonl`: one row per arm, set and map (6,400 rows).
  - `set` is `heldout` (the 400 maps of `fresh/detour-heldout-78`, greedy answer) or
    `benchmark` (the 400 released test maps, one sampled answer, as the reference
    evaluation scores it).
  - `away` on held-out rows is the number of moves away from the goal that the shortest
    safe route needs.
- `search.json`: each round's search totals, summed over its parts' `routes.jsonl`.
- **Reproduce:** `python scripts/verify_label_free.py`.

| Arm | Job | What it is | Held-out, of 400 | Benchmark, of 400 |
| --- | --- | --- | --- | --- |
| EB3 | 7088136 | The start model: round 3 of the earlier, smaller chain | 83 | 330 |
| e8000 | 7207178 | Label-free round 1 | 141 | 334 |
| e2 | 7213832 | Label-free round 2 | 160 | 343 |
| e3 | 7271268 | Label-free round 3 | 197 | 354 |
| n8000 | 7167924 | Route labels on 8,000 new maps | 162 | 345 |
| n24000 | 7168959 | Route labels on 32,000 new maps in all | 273 | 369 |
| p8000 | 7167925 | Labels on 8,000 maps, with the plan written before the route | 395 | 399 |
| h12000 | 7172913 | Labels on 12,000 maps that need two or more moves away | 275 | 375 |

| Round | Policy | Maps searched | Solved | Policy calls |
| --- | --- | --- | --- | --- |
| 1 | EB3 | 8,000 | 4,039 | 329,860 |
| 2 | e8000 | 11,961 | 4,268 | 587,623 |
| 3 | e2 | 31,693 | 16,179 | 1,298,747 |
