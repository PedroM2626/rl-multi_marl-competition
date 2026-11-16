"""A-60: the study's intermediate learning-curve points evaluated three untrained networks.

`ArenaSimulation` rotates the paradigm-to-slot assignment by `seed % 3`, and a checkpoint is named by slot and
paradigm. The curve points were played at `replicate_seed + 5000`, a different rotation, so none of the
replicate's checkpoints existed under the names the evaluation looked for and every team started from random
weights. Evaluating the *final* 500,000-step checkpoints of a committed run that way returned the same
0.05 / 0.917 / 0.0 the 25 %, 50 % and 75 % points had shown, whatever the weights.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import sys
import warnings
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from marl_arena.controllers import rl_controller
from marl_arena.systems.metrics import trustworthy_curve_points
from marl_arena.systems.simulation import ArenaSimulation


def _load_run_experiment():
    spec = importlib.util.spec_from_file_location("_curve_run_experiment", PROJECT_ROOT / "scripts" / "run_experiment.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_both_evaluation_offsets_keep_the_replicates_rotation() -> None:
    module = _load_run_experiment()
    for offset in (module.CURVE_SEED_OFFSET, module.FINAL_SEED_OFFSET):
        for seed in range(1, 31):
            assert ArenaSimulation.rotation_for_seed(seed + offset) == ArenaSimulation.rotation_for_seed(seed), \
                (offset, seed)
    # The value the study used before the fix is exactly the one that broke the rule.
    assert ArenaSimulation.rotation_for_seed(2 + 5000) != ArenaSimulation.rotation_for_seed(2)


def _warnings_when_loading(tmp_path: Path, monkeypatch, replicate_seed: int, evaluation_seed: int) -> list[str]:
    monkeypatch.setattr(rl_controller, "CONFIG",
                        dataclasses.replace(rl_controller.CONFIG, rl_checkpoint_dir=tmp_path))
    trained = ArenaSimulation(seed=replicate_seed, load_checkpoints=False)
    rl_controller.save_rl_checkpoints(trained.controllers)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ArenaSimulation(seed=evaluation_seed, domain_randomization=False, load_checkpoints=True)
    return [str(item.message) for item in caught if "No checkpoint" in str(item.message)]


@pytest.mark.parametrize("replicate_seed", [1, 2, 3])
def test_the_curve_evaluation_finds_the_replicates_checkpoints(tmp_path: Path, monkeypatch, replicate_seed: int) -> None:
    module = _load_run_experiment()
    missing = _warnings_when_loading(tmp_path, monkeypatch, replicate_seed, replicate_seed + module.CURVE_SEED_OFFSET)
    assert missing == []


def test_the_old_curve_offset_loaded_nothing(tmp_path: Path, monkeypatch) -> None:
    """The regression itself: seed 2 plus 5000 seats the paradigms differently and finds no checkpoint at all."""
    missing = _warnings_when_loading(tmp_path, monkeypatch, 2, 2 + 5000)
    assert len(missing) == 3


def test_a_summary_without_the_fix_keeps_only_its_final_curve_point() -> None:
    old = {"curve": [{"fraction": 0.25, "per_team": {}}, {"fraction": 0.5, "per_team": {}},
                     {"fraction": 0.75, "per_team": {}}, {"fraction": 1.0, "per_team": {}}]}
    assert [point["fraction"] for point in trustworthy_curve_points(old)] == [1.0]
    fixed = dict(old, curve_evaluated_at_training_rotation=True)
    assert [point["fraction"] for point in trustworthy_curve_points(fixed)] == [0.25, 0.5, 0.75, 1.0]
    assert trustworthy_curve_points({"curve": old["curve"][:2]}) == []
    assert trustworthy_curve_points({}) == []


def test_plot_study_draws_every_runs_dir_given(tmp_path, monkeypatch) -> None:
    """Experiment 2's runs live under ctde_arena/, so one figure needs `--runs-dir` more than once.

    The item-19 campaign named only the root tree at first and drew experiment 1 alone.
    """
    import json

    spec = importlib.util.spec_from_file_location("_plot_study_under_test", PROJECT_ROOT / "scripts" / "plot_study.py")
    plot_study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plot_study)

    def write_run(root: Path, experiment: str, paradigm: str) -> None:
        run = root / f"{experiment}_seed1" / "evaluation"
        run.mkdir(parents=True)
        points = [{"fraction": f, "per_team": {"Team 1": {"win_rate": f / 2}}} for f in (0.25, 0.5, 0.75, 1.0)]
        (run / "run_summary.json").write_text(json.dumps({
            "curve_evaluated_at_training_rotation": True, "paradigms": {"Team 1": paradigm}, "curve": points,
        }), encoding="utf-8")

    write_run(tmp_path / "root", "exp1", "CTDE")
    write_run(tmp_path / "second", "exp2", "CTDE-Comm")
    drawn = []
    real_subplots = plot_study.plt.subplots

    def spy(rows, columns, **kwargs):
        drawn.append(columns)
        return real_subplots(rows, columns, **kwargs)

    monkeypatch.setattr(plot_study.plt, "subplots", spy)
    monkeypatch.setattr(sys, "argv", ["plot_study.py", "--runs-dir", str(tmp_path / "root"),
                                      "--runs-dir", str(tmp_path / "second"), "--out", str(tmp_path / "out")])
    plot_study.main()
    assert drawn == [2], "one panel per experiment, from both runs directories"
    assert (tmp_path / "out" / "learning_curves.png").exists()
