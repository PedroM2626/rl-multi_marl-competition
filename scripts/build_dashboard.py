"""Build the offline research dashboard. Only include verified learning curves."""
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/runs_followup"
RESULTS = ROOT / "results/followup"


def series(path):
    run = json.loads(path.read_text())
    assert run["curve_evaluated_at_training_rotation"]
    assert run["completed_steps"] >= run["target_steps"]
    return {arm: {str(round(point["fraction"] * 100)): round(point["per_team"][team]["win_rate"], 6)
                  for point in run["curve"]} for team, arm in run["paradigms"].items()}


def dashboard():
    studies = {}
    for exp, tree in [("exp1", ROOT), ("exp2", ROOT / "ctde_arena")]:
        cache = RESULTS / f"{exp}_curves.json"
        paths = sorted((tree / "data/runs_jax_curves").glob(f"{exp}_seed*/evaluation/run_summary.json"))
        if not cache.exists():
            assert len(paths) == 10
            curves = {p.parents[1].name.split("_seed")[1]: series(p) for p in paths}
            cache.write_text(json.dumps(curves, indent=2))
        studies[f"JAX · {exp} · 500 mil passos"] = json.loads(cache.read_text())

    for name in ("matched", "width128", "mappo"):
        cache = RESULTS / name / "curves.json"
        if cache.exists():
            studies[f"{name} · 500 mil passos"] = json.loads(cache.read_text())

    pairs = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    with (ROOT / "results/cross_arena/blocks10.csv").open() as f:
        for row in csv.DictReader(f):
            arm = row["paradigm"]
            for other in row["triple"].split("|"):
                if other != arm:
                    entry = pairs[arm][other]
                    entry[0] += row["winner"] == arm
                    entry[1] += 1
    leagues = {}
    for path in [RESULTS / "pilot", *sorted((RESULTS / "league").glob("seed*"))]:
        if not (path / "leaderboard.json").exists():
            continue
        elo = defaultdict(dict)
        with (path / "elo_history.csv").open() as f:
            for row in csv.DictReader(f):
                elo[row["policy_id"]][row["generation"]] = round(float(row["elo"]), 1)
        leagues[path.name] = dict(elo=elo, evaluation=json.loads((path / "evaluation.json").read_text()))
    return dict(studies=studies, pairs=pairs, leagues=leagues)


if __name__ == "__main__":
    template = Path(__file__).with_name("dashboard.html").read_text(encoding="utf8")
    output = ROOT / "docs/dashboard.html"
    output.write_text(template.replace("__DATA__", json.dumps(dashboard(), allow_nan=False)), encoding="utf8")
    print(output)
