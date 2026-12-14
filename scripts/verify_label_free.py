"""Recompute the label-free rounds and their labelled comparisons from the staged per-map outcomes.

    python scripts/verify_label_free.py

Reads docs/experiments/label-free-outcomes/: `outcomes.jsonl` (each arm's greedy answer on
the 400 maps of fresh/detour-heldout-78 and its benchmark answer on the 400 released test
maps) and `search.json` (each round's search totals). Arms and readings are in
docs/DETOUR_SCALING_SPEC.md. Paired tests are exact McNemar by map
(spara.detour_scaling.paired)."""
import json
from collections import defaultdict
from pathlib import Path

from spara.detour_scaling import paired

FOLDER = Path(__file__).resolve().parents[1] / "docs/experiments/label-free-outcomes"
READINGS = (("e8000", "EB3"), ("e2", "e8000"), ("e3", "e2"), ("n8000", "e8000"), ("e2", "n8000"), ("e3", "n24000"),
            ("p8000", "n8000"), ("h12000", "n24000"))


def main():
    solved = defaultdict(lambda: defaultdict(dict))
    away = {}
    for line in (FOLDER / "outcomes.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        solved[r["arm"]][r["set"]][r["row_index"]] = r["success"]
        if r["set"] == "heldout":
            away[r["row_index"]] = min(r["away"], 3)
    keys = sorted(away)
    depths = {d: [k for k in keys if away[k] == d] for d in (1, 2, 3)}
    deep = depths[2] + depths[3]
    search = json.loads((FOLDER / "search.json").read_text(encoding="utf-8"))
    result = {
        "heldout": {arm: sum(sets["heldout"].values()) for arm, sets in solved.items()},
        "benchmark": {arm: sum(sets["benchmark"].values()) for arm, sets in solved.items()},
        "readings": {f"{a} vs {b}": paired(solved[a]["heldout"], solved[b]["heldout"], keys) for a, b in READINGS},
        "maps_by_moves_away": [len(depths[d]) for d in (1, 2, 3)],
        "heldout_by_moves_away": {arm: [sum(sets["heldout"][k] for k in depths[d]) for d in (1, 2, 3)] for arm, sets in solved.items()},
        "h12000_vs_n24000": {"two_or_more_away": paired(solved["h12000"]["heldout"], solved["n24000"]["heldout"], deep),
                             "one_away": paired(solved["h12000"]["heldout"], solved["n24000"]["heldout"], depths[1])},
        "search": search | {"total": {k: sum(r[k] for r in search.values()) for k in ("maps", "solved", "policy_calls")}},
    }
    print(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    main()
