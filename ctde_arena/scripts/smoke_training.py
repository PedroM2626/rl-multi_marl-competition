"""Run real PPO updates and verify all saved tensors in a fresh simulation."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


def main():
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as folder:
        os.environ.update(ARENA_DATA_DIR=folder, DOMAIN_RANDOMIZATION="false",
                          MATCH_DURATION_SECONDS="5", RL_LOG_EVERY_STEPS="50", RANDOM_SEED="2")
        sys.path.insert(0, str(root / "src"))
        from marl_arena.systems.simulation import ArenaSimulation
        from marl_arena.rl.actions import load_checkpoint

        subprocess.run([sys.executable, "scripts/train_rl.py", "--steps", "110", "--from-scratch",
                        *sys.argv[1:]], cwd=root, check=True)
        saved = Path(folder) / "checkpoints"
        log = json.loads((saved / "training_log.json").read_text())
        assert log["completed_steps"] == 110 and len(log["entries"]) >= 2
        assert log["entries"][-1]["final"]
        initial = ArenaSimulation(load_checkpoints=False)
        restored = ArenaSimulation(load_checkpoints=True)
        for team, ctrl in restored.controllers.items():
            disk = load_checkpoint(ctrl._checkpoint_path())
            before = initial.controllers[team].actor.state_dict()
            assert any(not np.array_equal(before[k], v) for k, v in disk["actor"].items())
            for kind in ("actor", "critic"):
                for key, value in getattr(ctrl, kind).state_dict().items():
                    assert np.isfinite(value).all()
                    np.testing.assert_array_equal(value, disk[kind][key])
        print("Verified PPO updates and reload of all three actors and critics.")


if __name__ == "__main__":
    main()
