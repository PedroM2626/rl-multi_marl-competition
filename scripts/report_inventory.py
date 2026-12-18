"""Regenerate the docs/09 artefact inventory from the files Git tracks, hashing their *committed* bytes.

The hash column is `git cat-file blob HEAD:<path>`, not the file on disk: this host checks text files out
with CRLF while the repository stores LF, so working-tree hashes are unreproducible from a Linux clone."""

from __future__ import annotations

import hashlib
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "09_reproducibility.md"

GROUPS = [
    (
        "Follow-up study",
        "Re-measured JAX curves, the A-64 learning-rate screen and league pilot. Full-budget runs are "
        "reported separately from pilots (docs/13).",
        ("results/followup/",),
    ),
    (
        "Promoted replicate",
        "The artefacts that match the current code. Chosen by `promote_run.py --seed median`, which is the "
        "replicate with the least L1 distance to the per-arm study means; `PROVENANCE.json` records the "
        "choice and the full run summary behind it.",
        ("data/checkpoints/", "data/metrics/", "data/exports/", "data/PROVENANCE.json",
         "ctde_arena/data/checkpoints/", "ctde_arena/data/metrics/", "ctde_arena/data/exports/",
         "ctde_arena/data/PROVENANCE.json"),
    ),
    (
        "Study aggregates",
        "Recomputed by `report_study.py`, `plot_study.py` and `report_cross_arena.py` from the per-replicate "
        "and per-match summaries. The round-robin rows are the pooled tables chapter 8 quotes: `blocks10.csv` "
        "and `blocks10.json` (ten checkpoint sets x five match streams, the current result -- every replicate "
        "either experiment trained), `blocks6.csv` "
        "(six sets, the peer pool of the arena-v2 control and of the headline two-scale agreement, kept at the "
        "count those comparisons are matched at), `blocks.csv` "
        "(the first three sets, kept because two of the three agreement statistics in [§ 8.11]"
        "(08_results.md#absolute-strength) are computed against its `blocks.json`), the v2 and capacity pools, "
        "and the `no_dr` pools at both replication counts -- `no_dr_blocks.csv` at ten sets is the current "
        "result, `no_dr_blocks3.csv` is the three-set pool it replaced, kept because [§ 8.13]"
        "(08_results.md#no-dr-pool) quotes its numbers as the correction.",
        ("results/study/", "results/cross_arena/narrow_64_blocks.csv",
         "results/cross_arena/narrow_64_blocks.json", "results/cross_arena/wide_256_blocks.csv",
         "results/cross_arena/wide_256_blocks.json",
         "results/cross_arena/blocks.csv", "results/cross_arena/blocks.json",
         "results/cross_arena/blocks6.csv", "results/cross_arena/blocks6.json",
         "results/cross_arena/blocks10.csv", "results/cross_arena/blocks10.json",
         "results/cross_arena/v2_blocks.csv", "results/cross_arena/v2_blocks.json",
         "results/cross_arena/no_dr_blocks.csv", "results/cross_arena/no_dr_blocks.json",
         "results/cross_arena/no_dr_blocks3.csv", "results/cross_arena/no_dr_blocks3.json"),
    ),
    (
        "The v3 campaign",
        "Everything `scripts/run_v3_campaign.sh` measured: the study re-trained on the JAX runtime "
        "(`study_jax/`) and with every docs/10 remedy on (`study_v3/`), each with `coupled_tests.json` "
        "([§ 8.14](08_results.md#v3)); the capacity arms at ten seeds on the same runtime "
        "([§ 8.13](08_results.md#capacity-ten)); the `no_dr` blocks against the random pool "
        "([§ 8.13](08_results.md#no-dr-absolute)); the study's blocks against the scripted opponent "
        "([§ 8.11](08_results.md#scripted-opponents)); and the uniform-random baseline in the symmetric "
        "arena ([§ 8.9](08_results.md#symmetric-baseline)). The training runs behind the four studies are "
        "git-ignored scratch under `data/runs_*/`.",
        ("results/study_jax/", "results/study_v3/", "results/ablation_jax_narrow_64/",
         "results/ablation_jax_wide_256/", "results/absolute_no_dr/", "results/scripted_ten/",
         "results/baseline_symmetric/"),
    ),
    (
        "docs/11 items 16 and 17",
        "What `scripts/run_item16_campaign.sh`, `scripts/run_remedy_readout.sh` and `scripts/analyse_spread.py` "
        "measured: the v3 checkpoints on the round-robin (`cross_arena/v3_blocks.*`, its fifty run directories "
        "under `cross_arena_v3_blocks/`), the random and the scripted scale ([§ 8.14](08_results.md#v3-pools)); the "
        "two slot remedies one key at a time on the JAX runtime; the re-reading of the JAX and published "
        "PyTorch checkpoints under flipped and cycled readouts (`readout_remedies/`, [§ 8.14](08_results.md#which-remedy)); "
        "and the finite-match binomial vs training variance decomposition (`results/readout_remedies/spread_analysis.json`).",
        ("results/cross_arena/v3_blocks.csv", "results/cross_arena/v3_blocks.json",
         "results/cross_arena_v3_blocks/", "results/absolute_v3/", "results/scripted_v3/",
         "results/ablation_jax_spawn_cycle/", "results/ablation_jax_symmetric/", "results/readout_remedies/"),
    ),
    (
        "QMIX/VDN smoke test and league mechanics check",
        "The two runs behind [§ 8.16](08_results.md#qmix-benchmark) and [§ 8.17](08_results.md#league-benchmark), "
        "both **mechanism checks and not measurements**: `scripts/train_qmix_study.py` trains QMIX, VDN and CTDE "
        "for 4,000 steps at three seeds (`study_qmix/`, its nine checkpoints in Git LFS), and "
        "`scripts/train_league.py` plays rating and payoff bookkeeping over freshly initialised controllers "
        "(`league_campaign/`) -- no policy carries weights from one league generation to the next "
        "([A-58](11_code_audit.md#the-league-campaign-trained-nothing-and-its-write-up-said-it-did)).",
        ("results/study_qmix/", "results/league_campaign/"),
    ),
    (
        "docs/11 item 19 and A-60",
        "What `scripts/run_item19_campaign.sh` measured: QMIX, VDN and CTDE under the study's own protocol -- ten "
        "seeds at 500,000 steps, 150 held-out greedy matches, the `seed % 3` slot rotation -- once with total "
        "trainable parameters matched (`study_qmix_matched/`) and once with every arm at width 128 "
        "(`study_qmix_width128/`), both with the QMIX loss masking dead agents ([§ 8.16](08_results.md#qmix-benchmark)); "
        "and the JAX replication re-run with learning-curve points that play the run's own networks "
        "(`study_jax_curves/`, [A-60](11_code_audit.md#the-intermediate-learning-curve-points-measured-untrained-networks)). "
        "The training runs are git-ignored scratch under `data/runs_qmix_*/`, `data/runs_jax_curves/` and "
        "`ctde_arena/data/runs_jax_curves/`; the "
        "QMIX checkpoints are versioned under `data/campaign_replicates/`.",
        ("results/study_qmix_matched/", "results/study_qmix_width128/", "results/study_jax_curves/"),
    ),
    (
        "Optimiser traces and the analysis of them",
        "`results/trace_analysis.json`: the KL, entropy and value-loss traces of the re-trained "
        "twenty replicates joined to the published per-replicate reads, with the two controls the "
        "analysis rests on recorded alongside it — every produced checkpoint hash-matches "
        "`data/training_replicates/`, and the re-trained held-out rates match `results/study/` to "
        "3.3e-05. The per-run `training_log.json` files themselves are git-ignored scratch under "
        "`data/runs_traces/`; this is the derived summary, reproducible with "
        "`scripts/analyse_traces.py` from a machine that has re-run the campaign.",
        ("results/trace_analysis.json",),
    ),
    (
        "Readout re-measurement",
        "The same replicates played twice, under argmax and under a fixed-temperature sample of the policy's "
        "own logits: `results/readout/T0` is the published readout replayed as a control, and `T0.5` / `T1` "
        "are the sampled arms. The schema is `run_study.py`'s, which is what lets "
        "`report_study.py --compare-to results/study` pair them against the study without a new instrument.",
        ("results/readout/",),
    ),
    (
        "Superseded round-robin pools",
        "The earlier replication counts of the same instrument, kept because chapter 8's history is quoted "
        "from them and not from the current table: `pairwise_first_run_600.json` is the first single-"
        "checkpoint run (600 matches) whose verdict was 'no pair separates'; `seeds/` holds the five 600-match "
        "runs that made up `replicates.csv` (3,000 matches, one checkpoint set, and the pooled analysis whose "
        "missing `harness_seed` key left every pair meeting 600 times -- [A-39](11_code_audit.md#the-pooled-"
        "round-robin-analysis-dropped-a-replication-column-from-its-match-key)); `replicates.json` is "
        "that 3,000-match report. None of them is evidence about the current ranking, and the chain 600 -> "
        "3,000 -> 9,000 -> 18,000 -> 30,000 is the reason every separation in "
        "[§ 8.10](08_results.md#cross-arena) is quoted with its replication count.",
        ("results/cross_arena/pairwise_first_run_600.json", "results/cross_arena/replicates.csv",
         "results/cross_arena/replicates.json", "results/cross_arena/seeds/"),
    ),
    (
        "Untrained baselines",
        "`random_baseline.py` output, 300 fixed-variant headless matches per mode. The uniform files are "
        "byte-identical between the trees because that mode never queries a network.",
        ("results/baseline/", "ctde_arena/results/baseline/"),
    ),
    (
        "Historical single-seed runs",
        "Superseded by the study but retained because [§ 8.2](08_results.md#historical-single-seed-runs) "
        "quotes them and their checkpoints no longer load into the current observation encoding.",
        ("data/historical_100k/", "ctde_arena/data/historical_100k/"),
    ),
    (
        "Training replicates behind the round-robin",
        "The checkpoint sets the round-robin is played over: one experiment-1 replicate and one "
        "experiment-2 replicate per block, ten blocks in `blocks10.csv`, the first six in `blocks6.csv` and "
        "the first three in `blocks.csv`. "
        "Versioned because the round-robin's claims rest on them while `**/data/runs*/` is git-ignored. "
        "`exp1_seed9+exp2_seed2` is byte-identical to the promoted checkpoints above, which is what makes "
        "that block a parity control. All ten are played: they are the twenty study replicates, each used "
        "exactly once, so no further block exists to add to this pool.",
        ("data/training_replicates/",),
    ),
    (
        "Campaign checkpoints behind the arm tables",
        "The three configuration-ablation sets of [§ 8.13](08_results.md#ablations), and the v3 and single-key "
        "sets of [§ 8.14](08_results.md#which-remedy), versioned for the same reason as the round-robin blocks "
        "-- the scratch they were trained into is git-ignored -- so an arm can be replayed without retraining "
        "it: twenty sets each for `no_dr`, `v3`, `spawn_cycle` and `symmetric` (seeds 1-10 of both experiments) "
        "and six for each capacity arm (seeds 1-3), plus ten sets each (seeds 1-10 of the single `exp3` tree) for the "
        "QMIX / VDN / CTDE arms `qmix_matched` and `qmix_width128` of [§ 8.16](08_results.md#qmix-benchmark). "
        "`MANIFEST.json` beside them records each arm's overrides "
        "and the study it is paired with, the hidden width and actor parameter count read out of each file's "
        "own weights, the arm's seed coverage, and a SHA-256 per file; no checkpoint format here stores "
        "capacity or configuration metadata, and the replay guard checks the manifest instead (A-56).",
        ("data/campaign_replicates/",),
    ),
    (
        "Environment provenance and governance",
        "The environment every measurement was taken in and the record of what is known about it: the two "
        "identical `pip freeze` locks of [§ 9.1](#verification-environment-actually-used), OSV's per-pin "
        "answer from [§ 9.10](#dependency-audit) -- for the measured lock and, since A-48, for each tree's "
        "runtime `requirements.txt` as well -- and the MIT grant over the whole repository.",
        ("requirements-measured.lock.txt", "ctde_arena/requirements-measured.lock.txt",
         "results/dependency_audit.json", "results/dependency_audit_runtime.json",
         "ctde_arena/results/dependency_audit_runtime.json", "LICENSE"),
    ),
    (
        "Ablation and arena-v2 campaigns",
        "`run_arena_v2_campaign.sh` and `run_ablation_campaign.sh` output, each aggregated by "
        "`run_study.py` from 500 k-step replicates: `no_dr` on seeds 1-10 (extended by "
        "`run_no_dr_extension.sh`), the two capacity arms on seeds 1-3, arena v2 on seeds 1-10, and "
        "`results/study_3m/` -- the same twenty replicates re-trained at the 3 M-step budget `main.py` "
        "ships with, which is the one arm whose single key is the budget. Every arm differs from "
        "`results/study/` by exactly one configuration key.",
        ("results/study_v2/", "results/study_3m/", "results/ablation_no_dr/",
         "results/ablation_narrow_64/", "results/ablation_wide_256/"),
    ),
    (
        "Absolute-strength evaluation",
        "`run_absolute_eval.py` output: one trained policy against two uniform-random controllers, trained "
        "slot rotated. `absolute_ten/` is the headline — ten checkpoint sets, 750 matches per architecture, "
        "the same population as the round-robin — and `absolute/`, `absolute_blocks/` and `absolute_six/` "
        "are its one-, three- and six-set predecessors, kept because the replication ladder is the "
        "section's finding. Each `summary.json` re-derives from its `matches.csv` with `--report-only`.",
        ("results/absolute/", "results/absolute_blocks/", "results/absolute_six/",
         "results/absolute_ten/"),
    ),
    (
        "Gameplay clips",
        "Rendered by `render_trailer.py` from the promoted replicate's trained policies; the JSON beside "
        "each clip records the seed, rotation, paradigm per slot and the per-frame alive and shot counts "
        "the caption asserts.",
        ("docs/assets/",),
    ),
    (
        "MLflow export and derived charts",
        "The 48 points that reached MLflow, plus the `plot_metrics.py` output for each tree.",
        ("ctde_arena/data/mlflow_export/", "exports/metrics/", "ctde_arena/exports/metrics/"),
    ),
]


def tracked_artefacts() -> list[str]:
    listing = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout
    return [
        p
        for p in listing.splitlines()
        if p.startswith(
            ("data/", "ctde_arena/data/", "exports/", "ctde_arena/exports/",
             "results/", "ctde_arena/results/", "docs/assets/",
             "requirements-measured.lock.txt", "ctde_arena/requirements-measured.lock.txt", "LICENSE")
        )
    ]


def committed_blob(path: str) -> bytes:
    """The bytes as Git will store them, not the bytes on this disk.

    The repository is committed with LF line endings and this host checks text files out with CRLF
    (`core.autocrlf=true`), so hashing the working tree published hashes that no Linux or macOS clone can
    reproduce -- for the text artefacts the two differ, and the table cannot be an integrity check while it
    describes one checkout configuration. A clone's `git verify-file` and a reader's own hash then agree
    with this table on every platform. Binary files are unaffected: Git does not convert them.

    The object is read from the *index* (`git cat-file blob :path`), not from `HEAD`, because the normal
    sequence here is stage the artefact, regenerate the table, commit: a `HEAD:` lookup fails on a file that
    is staged but not yet committed, and an unstaged edit must not leak into a published hash either. In CI,
    where the index mirrors the fresh checkout's commit, the two forms are the same object.
    """
    result = subprocess.run(["git", "cat-file", "blob", f":{path}"], cwd=ROOT,
                            capture_output=True, check=True).stdout
    return result


LFS_POINTER_HEADER = b"version https://git-lfs.github.com/spec/v1\n"


def content_identity(blob: bytes) -> tuple[int, str]:
    """(size, SHA-256) of the artefact a committed blob stands for.

    Checkpoints live in Git LFS, so their blob is a pointer; its `oid sha256:` and `size` lines are, by the
    LFS specification, the SHA-256 and byte count of the real file. Reading them keeps every row of the
    table describing the artefact a reader downloads, exactly as it did before the switch.
    """
    if blob.startswith(LFS_POINTER_HEADER):
        fields = dict(line.split(" ", 1) for line in blob.decode("ascii").splitlines() if " " in line)
        return int(fields["size"]), fields["oid"].removeprefix("sha256:")
    return len(blob), hashlib.sha256(blob).hexdigest()


def rows_for(paths: list[str]) -> list[str]:
    table = ["| Path | Bytes | SHA-256 |", "|---|---:|---|"]
    for path in sorted(paths):
        size, digest = content_identity(committed_blob(path))
        table.append(f"| `{path}` | {size:,} | `{digest}` |")
    return table


def main() -> None:
    tracked = tracked_artefacts()
    claimed: set[str] = set()
    blocks: list[str] = []
    skipped: list[str] = []
    for title, blurb, prefixes in GROUPS:
        members = [p for p in tracked if p.startswith(prefixes)]
        if not members:
            # A group can legitimately have no tracked files yet -- the campaign whose artefacts it describes
            # has not landed. Report that on stdout rather than publishing a table with a header and no rows.
            skipped.append(title)
            continue
        claimed.update(members)
        blocks.append("\n".join([f"**{title}.** {blurb}", ""] + rows_for(members)))
    ungrouped = sorted(set(tracked) - claimed)
    if ungrouped:
        raise SystemExit(f"artefacts match no group: {ungrouped}")

    header = [
        "## 9.7 Artefact inventory",
        "",
        f"Every versioned experiment artefact ({len(tracked)} files), with SHA-256 for integrity checking. "
        "Regenerate this section with `python scripts/report_inventory.py`; it is built from `git ls-files`, "
        "so it cannot drift from what is actually committed, and each hash is of the blob Git stores rather "
        "than of the file on disk — a text artefact checked out with CRLF on Windows hashes differently from "
        "the same committed bytes on Linux, and a reader on any platform should be able to reproduce this "
        "column.",
    ]
    body = "\n\n".join(blocks)
    start = re.search(r"^## 9\.7 Artefact inventory.*?(?=^## 9\.8)", DOC.read_text(encoding="utf-8"),
                      re.S | re.M)
    if not start:
        raise SystemExit("section 9.7 not found")
    text = DOC.read_text(encoding="utf-8")
    replacement = "\n".join(header) + "\n\n" + body + "\n\n"
    DOC.write_text(text[: start.start()] + replacement + text[start.end() :], encoding="utf-8")
    print(f"wrote {len(tracked)} artefact rows into docs/09_reproducibility.md"
          + (f"; groups with nothing tracked yet: {skipped}" if skipped else ""))


if __name__ == "__main__":
    main()
