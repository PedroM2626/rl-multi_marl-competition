"""Cross-experiment round-robin: all six architectures against a common pool of opponents.

The two experiments never meet during the study: experiment 1's CTE/DTE/CTDE only ever fight each other,
and experiment 2's VD/CAC/Comm only ever fight each other. That makes their win rates comparable to one
another only by assumption, because each is measured against opponents co-adapted to it. This script drops
that assumption: it takes the six *already trained and already versioned* policies and plays every
three-architecture combination against them, so all six end up measured on the same footing.

No training happens here, and no architecture is re-implemented. Each policy is driven by the controller
class from the tree that produced it: experiment 2's package is a strict superset of experiment 1's at the
network and PPO level, so it is the host package, and experiment 1's `rl_controller.py` is loaded from
source under an alias for the CTE/DTE/CTDE arms. Evaluating a policy under a re-implemented actuator would
silently invalidate the whole comparison, so the exact training code is reused instead.

Slot position is rotated within every triple, because the study already showed a slot effect can masquerade
as an architecture effect.

Run from experiment 2's directory (its package is the superset):

    cd ctde_arena && python ../scripts/run_cross_arena.py --matches-per-triple 30
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import itertools
import json
import math
import statistics
import sys
from dataclasses import replace
from pathlib import Path

CTDE_ROOT = Path(__file__).resolve().parents[1] / "ctde_arena"
ROOT_ROOT = CTDE_ROOT.parent

# The host package must be experiment 2's: its networks.py and ppo.py contain every class experiment 1
# uses plus the VD and Comm ones, so both trees' controllers resolve their imports against it.
SRC_DIR = CTDE_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

CAMPAIGN_MANIFEST = ROOT_ROOT / "data" / "campaign_replicates" / "MANIFEST.json"


def campaign_names() -> list[str]:
    """The ablation checkpoint sets that are versioned on this machine."""
    if not CAMPAIGN_MANIFEST.is_file():
        return []
    arms = json.loads(CAMPAIGN_MANIFEST.read_text(encoding="utf-8"))["arms"]
    # Only arms made of experiment 1's and experiment 2's replicates can be played here: the QMIX / VDN / CTDE arms
    # ("exp3") hold off-policy teams this harness has no controller for.
    return sorted(name for name, arm in arms.items() if {"exp1", "exp2"} <= set(arm["seeds"]))


CAMPAIGNS = campaign_names()

# Overrides that act only while a policy trains, so a replay need not run under them: the PPO update rule,
# domain randomisation (the harness supplies every match variant), the past-self opponent pool (inert while
# training is off) and spawn cycling, which CrossArena refuses outright.
TRAINING_ONLY_KEYS = {
    "RL_GAE_PER_AGENT", "RL_UPDATE_MINIBATCHES", "RL_TARGET_KL", "DOMAIN_RANDOMIZATION",
    "SPAWN_CYCLE_PER_MATCH", "RL_OPPONENT_POOL_PROB", "RL_OPPONENT_POOL_EVERY_MATCHES", "RL_OPPONENT_POOL_SIZE",
}

# Default policies: the promoted replicate of each experiment, versioned in the two data/ trees. The `.npz`
# form is what this runtime loads; the `.pt` beside each one is the file that produced the published numbers,
# and `scripts/convert_torch_checkpoints.py` is what stands between the two (A-45).
POLICIES = {
    "CTE": CTDE_ROOT.parent / "data" / "checkpoints" / "team_1_cte.npz",
    "DTE": CTDE_ROOT.parent / "data" / "checkpoints" / "team_2_dte.npz",
    "CTDE": CTDE_ROOT.parent / "data" / "checkpoints" / "team_3_ctde.npz",
    "CTDE-VD": CTDE_ROOT / "data" / "checkpoints" / "team_2_ctde-vd.npz",
    "CTDE-CAC": CTDE_ROOT / "data" / "checkpoints" / "team_3_ctde-cac.npz",
    "CTDE-Comm": CTDE_ROOT / "data" / "checkpoints" / "team_1_ctde-comm.npz",
}
# Which architectures experiment 1's controller class was written for.
ROOT_PARADIGMS = {"CTE", "DTE", "CTDE"}
DRAW_TEAM = "draw"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matches-per-triple", type=int, default=30)
    parser.add_argument("--seed", type=int, default=1, help="harness seed: the match stream, not the policy")
    parser.add_argument(
        "--exp1-replicate", type=int, default=None,
        help="training seed of the experiment 1 policies, loaded from data/runs/exp1_seedN"
    )
    parser.add_argument(
        "--exp2-replicate", type=int, default=None,
        help="training seed of the experiment 2 policies, loaded from data/runs/exp2_seedN"
    )
    parser.add_argument(
        "--campaign", default="", choices=["", *CAMPAIGNS],
        help="play an ablation set from data/campaign_replicates instead of the study replicates; needs "
             "both replicate flags, and requires the running RL_HIDDEN_DIM to match the set's capacity"
    )
    parser.add_argument("--out", type=Path, default=Path("results/cross_arena"))
    parser.add_argument(
        "--fixed-rotation", action="store_true",
        help="do not cycle slot permutations; keep the paradigms in the order given"
    )
    parser.add_argument(
        "--self-check", action="store_true",
        help="replay experiment 1's own triple and compare against its recorded held-out win rates"
    )
    return parser.parse_args()


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def wilson(wins: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """Same estimator the study uses, loaded from scripts/report_study.py when available."""
    if trials == 0:
        return (0.0, 0.0)
    p = wins / trials
    denom = 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denom
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denom
    return (centre - half, centre + half)


def replicate_policies(exp1_seed: int, exp2_seed: int, campaign: str = "") -> dict[str, Path]:
    """The six policies taken from named *training* replicates instead of the promoted ones.

    Without this the round-robin measures two particular checkpoints per architecture and cannot say
    anything about the architectures. With it, a block is one training run per experiment, and the spread
    across blocks is the training variance the study has not been able to resolve.

    `campaign` selects the ablation set of the same name (`no_dr`, `narrow_64`, `wide_256`) from
    `data/campaign_replicates/`, so a policy trained under a different configuration can be played against
    the committed ones. The capacity guard in `check_campaign_capacity` is what makes that safe.
    """
    if campaign:
        versioned = ROOT_ROOT / "data" / "campaign_replicates" / campaign
    else:
        versioned = ROOT_ROOT / "data" / "training_replicates"
    scratch_name = "runs"
    # Which tree a study run wrote experiment 2 into depends on how it was launched: the study's are under
    # the repository root (`data/runs/exp2_seedN`), some campaigns wrote theirs under `ctde_arena/`. Both
    # are searched rather than guessed. Only the study arm gets this fallback at all: a named campaign must
    # resolve from `data/campaign_replicates/`, or its pool would be measured on weights that are not
    # committed and therefore not the weights a reader can replay.
    scratch_roots = (ROOT_ROOT, CTDE_ROOT)
    out: dict[str, Path] = {}
    for experiment, seed, paradigms in (
        ("exp1", exp1_seed, ("CTE", "DTE", "CTDE")),
        ("exp2", exp2_seed, ("CTDE-VD", "CTDE-CAC", "CTDE-Comm")),
    ):
        # Prefer the versioned copy so a reader who clones the repository runs the same policies; the
        # git-ignored study scratch is only present on the machine that produced them.
        directory = versioned / f"{experiment}_seed{seed}"
        if not directory.is_dir():
            if campaign:
                raise SystemExit(
                    f"campaign {campaign}: {experiment}_seed{seed} is not versioned under "
                    f"{versioned.relative_to(ROOT_ROOT).as_posix()}. An ablation arm is only ever played "
                    f"from its committed checkpoints -- running scripts/version_campaign_checkpoints.py "
                    f"is what makes that true, and silently reading the git-ignored scratch here would "
                    f"publish a pool whose weights are not in the repository")
            candidates = [root / "data" / scratch_name / f"{experiment}_seed{seed}" / "checkpoints"
                          for root in scratch_roots]
            directory = next((path for path in candidates if path.is_dir()), candidates[0])
        if not directory.is_dir():
            raise SystemExit(f"no such training replicate: {experiment}_seed{seed}")
        for paradigm in paradigms:
            slug = paradigm.lower()
            # .npz first: this runtime cannot read a .pt at all (A-45), and every committed set now carries
            # both forms, the .pt being the file that produced the published tables.
            found = sorted(directory.glob(f"*_{slug}.npz")) or sorted(directory.glob(f"*_{slug}.pt"))
            if not found:
                raise SystemExit(
                    f"no loadable {paradigm} checkpoint in {directory}. The runtime reads .npz; the archive "
                    f"stores .pt, so run python scripts/convert_torch_checkpoints.py once to produce the "
                    f"loadable form from the committed files.")
            if len(found) != 1:
                raise SystemExit(
                    f"expected one {paradigm} checkpoint in {directory}, found {[m.name for m in found]}"
                )
            out[paradigm] = found[0]
    return out


def check_campaign_capacity(campaign: str) -> None:
    """Refuse to play an ablation set whose capacity the running configuration cannot hold.

    A `.pt` here stores `{"paradigm", "actor"}` and no shape metadata, and `RL_HIDDEN_DIM` defaults to 128,
    so the narrow and wide arms would otherwise fail inside a `load_state_dict` shape error -- or, if a
    reader swapped checkpoints between sets, be played at a width they were never trained at. The manifest
    records the width read out of each set's own weights, which is the only statement about capacity this
    repository can make without re-running the campaign script's `env` line.

    The same holds for every key that shapes a network or the game it was trained in (v3 changes the
    observation, the message rounds, the VD critic, the layout and, through RL_PARAM_TARGET, a width per
    architecture), so each such override the manifest recorded must be what this process runs with. Keys
    that only act during training -- the update rule, domain randomisation (the harness supplies every
    variant), the past-self pool and spawn cycling (see TRAINING_ONLY_KEYS) -- are not compared.
    """
    import os

    from marl_arena.config import CONFIG
    from marl_arena.controllers.rl_controller import ALL_PARADIGMS, matched_hidden_dim

    manifest = json.loads(CAMPAIGN_MANIFEST.read_text(encoding="utf-8"))
    arm = manifest["arms"].get(campaign)
    if arm is None:
        raise SystemExit(f"no campaign {campaign!r} in {CAMPAIGN_MANIFEST.relative_to(ROOT_ROOT)}; "
                         f"known arms: {sorted(manifest['arms'])}")
    for key, value in arm["overrides"].items():
        if key in TRAINING_ONLY_KEYS or key == "RL_HIDDEN_DIM":
            continue
        running = os.environ.get(key, "")
        if running.strip().lower() != str(value).strip().lower():
            raise SystemExit(f"{campaign} was trained with {key}={value}, this run has {key}={running or '(unset)'}; "
                             f"export {key}={value} to replay the arm")
    by_slug = {paradigm.lower(): paradigm for paradigm in ALL_PARADIGMS}
    for name, entry in arm["sets"].items():
        for file, shape in entry["files"].items():
            paradigm = by_slug[Path(file).stem.split("_", 2)[2]]
            expected = (matched_hidden_dim(paradigm, CONFIG.rl_param_target) if CONFIG.rl_param_target
                        else CONFIG.rl_hidden_dim)
            width = shape["hidden_dim"]
            if width != expected:
                raise SystemExit(f"{campaign}/{name}/{file} was trained at width {width}, this run would build "
                                 f"{expected}; export RL_HIDDEN_DIM={width} to replay the arm"
                                 if not CONFIG.rl_param_target else
                                 f"{campaign}/{name}/{file} was trained at width {width}, RL_PARAM_TARGET="
                                 f"{CONFIG.rl_param_target} builds {expected} here")


class CrossArena:
    """Owns one simulation whose match variant is supplied per match rather than sampled."""

    def __init__(self, seed: int, policies: dict[str, Path] | None = None):
        self.policies = policies or POLICIES
        from marl_arena.config import CONFIG
        from marl_arena.controllers.rl_controller import resolve_device, set_rl_training
        from marl_arena.systems.match_variant import create_default_variant
        from marl_arena.systems.simulation import ArenaSimulation

        # Spawn cycling would move each team off the position the harness assigned it. (The past-self pool
        # needs no such check: OpponentPool.begin_match freezes nobody while training is off, as it is here.)
        if CONFIG.spawn_cycle_per_match:
            raise SystemExit("SPAWN_CYCLE_PER_MATCH is a training remedy; the harness assigns every team's spawn "
                             "itself, so replay with it off")
        self.config = CONFIG
        self.device = resolve_device()
        self.set_training = set_rl_training
        self.base_variant = create_default_variant(CONFIG, rotation=0)
        self.ctde_controller = __import__(
            "marl_arena.controllers.rl_controller", fromlist=["RLTeamController"]
        ).RLTeamController
        # The two trees used to carry separate copies of the engine, so experiment 1's class was loaded from
        # its own file. There is one engine now (A-11): both names are the same class.
        self.root_controller = self.ctde_controller
        self.load_checkpoint = __import__(
            "marl_arena.rl.actions", fromlist=["load_checkpoint"]
        ).load_checkpoint

        class _Sim(ArenaSimulation):
            def __init__(inner, pending):
                # Set before super().__init__(): the base constructor plays reset_match() itself, and
                # that is what calls _sample_next_variant below.
                inner.pending = pending
                super().__init__(
                    seed=seed, domain_randomization=False, load_checkpoints=False, paradigm_rotation=0
                )

            def _sample_next_variant(inner):
                inner.variant_counter += 1
                return inner.pending

        self._sim_cls = _Sim
        self.sim = _Sim(self.base_variant)

    def _variant_for(self, paradigms: tuple[str, str, str]) -> object:
        spawns = tuple(
            replace(spec, paradigm=paradigm)
            for spec, paradigm in zip(self.base_variant.team_spawns, paradigms, strict=True)
        )
        return replace(self.base_variant, team_spawns=spawns)

    def policy_controller(self, team_name: str, paradigm: str, slot: int):
        """One controller for one paradigm, driven by its own tree's class and loaded with its weights.

        Exposed because the absolute-strength evaluation needs a single policy on the field rather than a
        whole triple, and duplicating the class dispatch and the payload check there is how the two would
        start to disagree about what "loaded correctly" means.
        """
        cls = self.root_controller if paradigm in ROOT_PARADIGMS else self.ctde_controller
        controller = cls(team_name, paradigm, self.config.random_seed + 7 * slot, self.device, False)
        path = self.policies[paradigm]
        payload = self.load_checkpoint(path, self.device)
        if payload.get("paradigm") != paradigm:
            raise SystemExit(f"{path.name} records paradigm {payload.get('paradigm')!r}, expected {paradigm!r}")
        controller.actor.load_state_dict(payload["actor"])
        if controller.critic is not None and "critic" in payload:
            controller.critic.load_state_dict(payload["critic"])
        return controller

    def _controllers_for(self, paradigms: tuple[str, str, str]) -> dict:
        return {
            spec.team_name: self.policy_controller(spec.team_name, paradigm, slot)
            for slot, (spec, paradigm) in enumerate(zip(self.base_variant.team_spawns, paradigms, strict=True))
        }

    def play(self, paradigms: tuple[str, str, str], matches: int,
             fixed_rotation: bool = False) -> list[dict[str, object]]:
        """Play `matches` matches of this triple, cycling the six slot permutations.

        `fixed_rotation` pins the paradigms to the slots they were given, which is what the study's own
        held-out evaluation did; it exists so the harness can be checked against a recorded number rather
        than only against its own output.
        """
        permutations = [tuple(paradigms)] if fixed_rotation else list(itertools.permutations(paradigms))
        rows: list[dict[str, object]] = []
        for index in range(matches):
            order = permutations[index % len(permutations)]
            # The variant has to be staged before reset_match(), because that is what reads the spawn
            # centres and hands each team its paradigm label.
            self.sim.pending = self._variant_for(order)
            self.sim.controllers = self._controllers_for(order)
            self.set_training(self.sim.controllers, False)
            self.sim.reset_match()

            dt = self.config.sim_step_dt
            while not self.sim.step(dt):
                pass
            result = self.sim.finish_match()
            # team_rows carries the paradigm straight from the variant this match was built with, so the
            # labels below are the engine's own account of who played, not this script's bookkeeping.
            winner_paradigm = next(
                (row["paradigm"] for row in result.team_rows if row["winner"]), DRAW_TEAM
            )
            for row in result.team_rows:
                rows.append({
                    "triple": "|".join(sorted(paradigms)),
                    "slot": row["team_name"],
                    "paradigm": row["paradigm"],
                    "match": index,
                    "permutation": index % len(permutations),
                    "winner": winner_paradigm,
                    "eliminations": row["eliminations"],
                    "remaining_agents": row["remaining_agents"],
                    "survival_seconds": round(row["mean_survival_time"], 3),
                    "shots": row["shots_hit"] + row["shots_missed"],
                    "shots_hit": row["shots_hit"],
                    "duration_seconds": round(result.duration_seconds, 2),
                })
        return rows


def summarise(rows: list[dict[str, object]]) -> dict[str, object]:
    by_paradigm: dict[str, dict[str, float]] = {}
    for row in rows:
        stats = by_paradigm.setdefault(row["paradigm"], {
            "wins": 0, "matches": 0, "draws": 0, "eliminations": 0, "survival": 0.0,
            "shots": 0, "hits": 0, "timeouts": 0,
        })
        stats["matches"] += 1
        stats["eliminations"] += row["eliminations"]
        stats["survival"] += row["survival_seconds"]
        stats["shots"] += row["shots"]
        stats["hits"] += row["shots_hit"]
        if row["winner"] == DRAW_TEAM:
            stats["draws"] += 1
        elif row["winner"] == row["paradigm"]:
            stats["wins"] += 1
        if row["duration_seconds"] >= 89.0:
            stats["timeouts"] += 1

    table = {}
    for paradigm, stats in sorted(by_paradigm.items()):
        matches = stats["matches"]
        lo, hi = wilson(int(stats["wins"]), int(matches))
        table[paradigm] = {
            "matches": int(matches),
            "wins": int(stats["wins"]),
            "win_rate": round(stats["wins"] / matches, 4),
            "wilson_95_ci": [round(lo, 4), round(hi, 4)],
            "draw_rate": round(stats["draws"] / matches, 4),
            "timeout_rate": round(stats["timeouts"] / matches, 4),
            "eliminations_per_match": round(stats["eliminations"] / matches, 3),
            "mean_survival_seconds": round(stats["survival"] / matches, 2),
            "shots_per_match": round(stats["shots"] / matches, 2),
            # Shots per second the team had agents alive (three agents' worth of `survival_seconds`, which is
            # a per-agent mean): the unnormalised shot column cannot separate firing restraint from dying early.
            "shots_per_alive_second": (round((stats["shots"] / matches) / (3 * stats["survival"] / matches), 4)
                                        if stats["survival"] > 0 else 0.0),
            "shot_accuracy": round(stats["hits"] / max(stats["shots"], 1), 4),
        }
    return table


def main() -> None:
    args = parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if args.self_check:
        # Two checks, one per controller class: replaying experiment 1's triple exercises the aliased
        # experiment 1 controller, and replaying experiment 2's exercises the host one. Validating only
        # the first would leave the second silently mis-driving three of the six policies.
        #
        # With --fixed-rotation the replay uses the same seed and the same slot order as the recorded
        # evaluation. Greedy action selection is deterministic given the weights and the observation
        # stream, so that run should reproduce the recorded win rates closely; a gap that survives it is
        # an instrument difference, not sampling noise.
        homes = {"experiment 1": (ROOT_ROOT, 9), "experiment 2": (CTDE_ROOT, 2)}
        matches = args.matches_per_triple or 150
        for label, (tree, home_seed) in homes.items():
            provenance = json.loads(
                (tree / "data" / "PROVENANCE.json").read_text(encoding="utf-8")
            )["summary"]
            recorded = provenance["held_out_greedy"]["per_team"]
            expected = {provenance["paradigms"][team]: stats["win_rate"] for team, stats in recorded.items()}
            # The slot order has to come from the record itself. Hard-coding the paradigms in alphabetical
            # order silently puts every arm in a different spawn corner than the one it was measured in,
            # and slot position is exactly the confound the study rotates to control.
            home = tuple(provenance["paradigms"][f"Team {n}"] for n in (1, 2, 3))
            seed = home_seed if args.fixed_rotation else args.seed
            rows = CrossArena(seed).play(home, matches, fixed_rotation=args.fixed_rotation)
            table = summarise(rows)
            mode = ("same seed and same slot order as the record" if args.fixed_rotation
                    else f"seed {args.seed} and all six slot permutations cycled")
            print(f"\nself-check {label}: {matches} matches replayed here, {mode}; "
                  "recorded column is its 150 held-out matches")
            print("| paradigm | this harness | recorded held-out | difference |")
            print("|---|---:|---:|---:|")
            for paradigm in home:
                here = table[paradigm]["win_rate"]
                print(f"| {paradigm} | {here:.3f} | {expected[paradigm]:.3f} | {here - expected[paradigm]:+.3f} |")
        return

    policies = POLICIES
    block = "promoted"
    if args.exp1_replicate is not None or args.exp2_replicate is not None:
        if args.exp1_replicate is None or args.exp2_replicate is None:
            raise SystemExit("--exp1-replicate and --exp2-replicate must be given together")
        policies = replicate_policies(args.exp1_replicate, args.exp2_replicate, args.campaign)
        block = f"exp1_seed{args.exp1_replicate}+exp2_seed{args.exp2_replicate}"
        if args.campaign:
            check_campaign_capacity(args.campaign)
            block = f"{args.campaign}:{block}"
    elif args.campaign:
        raise SystemExit("--campaign names a set of training replicates, so it needs both "
                         "--exp1-replicate and --exp2-replicate")
    arena = CrossArena(args.seed, policies)

    triples = list(itertools.combinations(sorted(POLICIES), 3))
    all_rows: list[dict[str, object]] = []
    for position, triple in enumerate(triples, 1):
        rows = arena.play(triple, args.matches_per_triple)
        all_rows.extend(rows)
        print(f"[{position:2d}/{len(triples)}] {'|'.join(triple)} done "
              f"({position * len(triple) * args.matches_per_triple} team-matches)", flush=True)

    out_dir = args.out if args.out.is_absolute() else ROOT_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "matches.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)

    table = summarise(all_rows)
    matches_played = len(all_rows) // 3
    summary = {
        "design": "all C(6,3) architecture triples, each played to completion with slot rotation",
        "policies": {p: path.relative_to(ROOT_ROOT).as_posix() for p, path in policies.items()},
        "triples": len(triples),
        "matches_per_triple": args.matches_per_triple,
        "matches_played": matches_played,
        "team_matches": len(all_rows),
        "seed": args.seed,
        "training_block": block,
        "campaign": args.campaign or "study",
        "arena": {
            "arena_size": arena.base_variant.arena_size,
            "match_duration_seconds": arena.base_variant.match_duration_seconds,
            "domain_randomization": False,
            "hidden_dim": arena.config.rl_hidden_dim,
            # Snapshot of the A-34 knobs. The round-robin can now be played under a different termination
            # or reward rule, and a pooled table that cannot tell the two instruments apart would
            # attribute a rule effect to an architecture.
            "reward": {
                "alive_bonus": arena.config.reward_alive_bonus,
                "alive_decay_half_life_s": arena.config.reward_alive_decay_half_life,
                "kill": arena.config.reward_kill,
                "death": arena.config.reward_death,
                "hit": arena.config.reward_hit,
                "cap_awards_win": arena.config.termination_cap_awards_win,
            },
        },
        "per_architecture": table,
        "chance_level": round(1 / 3, 4),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n{matches_played} matches over {len(triples)} triples\n")
    print("| architecture | win rate | 95 % CI | vs 1/3 | draws | timeouts | elim./match | survival | shots "
          "| shots/alive-s | accuracy |")
    print("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for paradigm, stats in sorted(table.items(), key=lambda kv: -kv[1]["win_rate"]):
        print(
            f"| {paradigm} | **{stats['win_rate']:.3f}** | [{stats['wilson_95_ci'][0]:.3f}, "
            f"{stats['wilson_95_ci'][1]:.3f}] | {stats['win_rate'] - 1/3:+.3f} "
            f"| {stats['draw_rate']:.3f} | {stats['timeout_rate']:.3f} "
            f"| {stats['eliminations_per_match']:.2f} | {stats['mean_survival_seconds']:.1f}s "
            f"| {stats['shots_per_match']:.1f} | {stats['shots_per_alive_second']:.2f} "
            f"| {stats['shot_accuracy']:.4f} |"
        )
    print(f"\nwrote {out_dir / 'matches.csv'} and {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
