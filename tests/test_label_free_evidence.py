import importlib.util
from pathlib import Path


def run(name):
    path = Path(__file__).parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main()


def test_staged_outcomes_reproduce_the_label_free_results():
    result = run("verify_label_free")
    assert result["heldout"] == {"EB3": 83, "e8000": 141, "e2": 160, "e3": 197, "n8000": 162, "n24000": 273,
                                 "p8000": 395, "h12000": 275}
    assert result["benchmark"] == {"EB3": 330, "e8000": 334, "e2": 343, "e3": 354, "n8000": 345, "n24000": 369,
                                   "p8000": 399, "h12000": 375}
    gained = {name: (r["only_first"], r["only_second"]) for name, r in result["readings"].items()}
    assert gained == {"e8000 vs EB3": (61, 3), "e2 vs e8000": (33, 14), "e3 vs e2": (45, 8), "n8000 vs e8000": (51, 30),
                      "e2 vs n8000": (35, 37), "e3 vs n24000": (15, 91), "p8000 vs n8000": (233, 0),
                      "h12000 vs n24000": (58, 56)}
    assert round(result["readings"]["e2 vs e8000"]["p"], 3) == 0.008
    assert round(result["readings"]["e2 vs n8000"]["p"], 2) == 0.91
    assert result["maps_by_moves_away"] == [288, 64, 48]
    assert result["heldout_by_moves_away"]["e3"] == [182, 15, 0]
    assert result["heldout_by_moves_away"]["p8000"] == [286, 61, 48]
    halves = result["h12000_vs_n24000"]
    assert (halves["two_or_more_away"]["first"], halves["two_or_more_away"]["second"]) == (76, 40)
    assert (halves["one_away"]["first"], halves["one_away"]["second"]) == (199, 233)
    assert result["search"]["total"] == {"maps": 51654, "solved": 24486, "policy_calls": 2216230}
