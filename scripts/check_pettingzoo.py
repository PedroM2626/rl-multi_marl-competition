"""Optional integration suite using the upstream PettingZoo tests."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pettingzoo.test import parallel_api_test, parallel_seed_test
from marl_arena.env import ArenaParallelEnv


def create_env():
    return ArenaParallelEnv(domain_randomization=True)


if __name__ == "__main__":
    parallel_api_test(create_env(), num_cycles=1000)
    parallel_seed_test(create_env, num_cycles=100)
    print("Passed parallel seed test")
