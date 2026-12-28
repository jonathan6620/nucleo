"""Offline checks for the public fleet route. Use synthetic structures and alignments."""

from __future__ import annotations

import csv
import hashlib
import importlib
import io
import json
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import batch_release
import fleet
import fleet_pool
import fleet_summary
import panel
import relax_panel as rp
import score_fleet
import screen_fleet


class FleetTests(unittest.TestCase):
    def test_frozen_subset(self) -> None:
        sums = (
            (HERE.parents[3] / "release_data/eval_inputs.SHA256SUMS")
            .read_text()
            .splitlines()
        )
        files = [e for n in panel.PANEL for e in fleet.sources(n).values()]
        self.assertEqual(len(files), 45)
        self.assertEqual(len({e["path"] for e in files}), 45)
        release = {
            p.removeprefix("./"): h
            for h, p in (s.split() for s in sums if s.strip() and not s.startswith("#"))
        }
        for e in files:
            self.assertEqual(release[e["path"]], e["sha256"])

    def synthetic(self, root: Path) -> None:
        job = {
            "name": "TEST",
            "sequences": [
                {"rnaSequence": {"count": 1, "sequence": "AC"}},
                {"ligand": {"count": 1, "ligand": "CCD_MG"}},
            ],
        }
        data = {
            "input.json": json.dumps([job]),
            "msa": ">query\nAC\n",
            "A.templates.csv": "ID,resname,"
            + ",".join(f"{a}_{k}" for k in range(1, 6) for a in "xyz")
            + "\n"
            + "".join(
                f"A_{i},{r},"
                + ",".join(str(k) for k in range(1, 6) for _ in "xyz")
                + "\n"
                for i, r in enumerate("AC", 1)
            ),
        }
        manifest = {}
        for f, body in data.items():
            (root / f).write_text(body)
            manifest[f] = {
                "path": f,
                "sha256": hashlib.sha256(body.encode()).hexdigest(),
            }
        for mock in (
            patch.dict(panel.PANEL, {"TEST": {"length": 2}}),
            patch.object(fleet, "sources", return_value=manifest),
        ):
            mock.start()
            self.addCleanup(mock.stop)

    def test_member_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.synthetic(root)
            for m in fleet.MEMBERS:
                job = fleet.job(root, "TEST", m)
                self.assertEqual(
                    len(job["sequences"]), 1 if m in ("PDB-2", "Distilled-1") else 2
                )
                if len(job["sequences"]) > 1:
                    self.assertEqual(
                        job["sequences"][1], {"ligand": {"id": "B", "ccdCodes": ["MG"]}}
                    )
                slots = job.get("nucleo", {}).get("templates", [])
                self.assertEqual(len(slots), 0 if m == "PDB-1" else 4)
                for i, slot in enumerate(slots, 1):
                    self.assertIn(f"? {i}.0 {i}.0 {i}.0", slot["text"])
                fleet.prepare(root, root / m, "TEST", m)
                self.assertEqual(
                    len((root / m / "batch.txt").read_text().splitlines()), 3
                )
                with self.assertRaises(FileExistsError):
                    fleet.prepare(root, root / m, "TEST", m)
            (root / "A.templates.csv").write_text("altered")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                fleet.job(root, "TEST", "PDB-2")

    def test_batch_order_and_paths(self) -> None:
        names = ["9CFN", "MOL9"]
        for m in fleet.MEMBERS:
            lines = fleet.batch_text(names, m).decode().splitlines()
            self.assertEqual(len(lines), 6)
            for i, line in enumerate(lines):
                seed = 101 + i // 2
                n = names[i % 2]
                stem = f"{n}/{m}/{n}_{seed}"
                self.assertEqual(
                    line, f"{stem}/fold.cif --job={stem}/input.json --seed={seed}"
                )

    def test_release_batch_uses_the_same_checked_files(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.synthetic(root)
            api = SimpleNamespace(
                extract_target_name=lambda job: job[0]["name"],
                build_variant_json=lambda job, member, msa, tpl: [
                    {"target": job[0]["name"], "msa": msa, "template": tpl}
                ],
            )
            self.assertEqual(
                batch_release.variant(api, "PDB-2", root, "TEST"),
                {
                    "target": "TEST",
                    "msa": {"A": root / "msa"},
                    "template": {"A": root / "A.templates.csv"},
                },
            )
            (root / "msa").write_text("changed alignment")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                batch_release.variant(api, "PDB-2", root, "TEST")

    def test_release_cache_control_changes_only_the_environment_flag(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            options = ["--nucleo", folder, "--features", folder]
            commands = {"PDB-2": ["release", "predict_rna.py"]}
            calls = []
            for switch, expected in (([], "1"), (["--keep-cache"], "0")):
                out = Path(folder) / expected
                out.mkdir()
                args = [
                    "batch_release.py",
                    *options,
                    "--out",
                    str(out),
                    *switch,
                    "9CFN",
                ]
                with (
                    patch.object(sys, "argv", args),
                    patch.object(batch_release, "prepare", return_value=commands),
                    patch("batch_release.subprocess.run") as launch,
                    patch.object(sys, "stdout", io.StringIO()),
                ):
                    batch_release.main()
                launch.assert_called_once()
                self.assertEqual(launch.call_args.args, (commands["PDB-2"],))
                env = launch.call_args.kwargs["env"].copy()
                variable = "NUCLEO_EMPTY_CACHE_BETWEEN_BLOCKS"
                self.assertEqual(env.pop(variable), expected)
                self.assertEqual(
                    (out / "cache_policy.txt").read_text(), f"{variable}={expected}\n"
                )
                calls.append(env)
            self.assertEqual(calls[0], calls[1])

    def test_compact_pair_completeness(self) -> None:
        path = HERE / "fleet_results.csv"
        panel_scores = fleet_summary.read(path)
        self.assertEqual(set(panel_scores["native"]), set(fleet_summary.published()))
        times = fleet_summary.table(HERE / "fleet_times.csv")
        pairs = {(n, a) for n in panel.PANEL for a in fleet_summary.ARMS}
        self.assertEqual(len(times), len(pairs))
        self.assertEqual({(r["target"], r["runner"]) for r in times}, pairs)
        for row in times:
            self.assertGreaterEqual(float(row["process_s"]), float(row["log_s"]))
            self.assertGreater(float(row["log_s"]), 0)
            label = (
                ("cold" if row["target"] == "9CFN" else "warm")
                if row["runner"] == "native"
                else "na"
            )
            self.assertEqual(row["cache"], label)
        lines = path.read_text().splitlines()
        with tempfile.TemporaryDirectory() as folder:
            altered = Path(folder) / "scores.csv"
            for invalid in (lines[:-1], [*lines, lines[-1]]):
                altered.write_text("\n".join(invalid) + "\n")
                with self.assertRaises(ValueError):
                    fleet_summary.read(altered)

    def test_altered_batch_cannot_be_selected_or_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.synthetic(root)
            out = root / "batched"
            args = ["--features", folder, "--out", str(out), "--batch", "TEST"]
            with patch.object(sys, "argv", ["fleet.py", "prepare", *args]):
                fleet.main()
            manifest = out / "batch-PDB-2.txt"
            self.assertEqual(manifest.read_bytes(), fleet.batch_text(["TEST"], "PDB-2"))
            manifest.write_text("incomplete\n")
            with (
                patch.object(sys, "argv", ["fleet.py", "select", *args]),
                self.assertRaisesRegex(ValueError, "unexpected batch"),
            ):
                fleet.main()
            self.assertFalse((out / "TEST/selected.json").exists())
            with (
                patch.object(sys, "argv", ["fleet.py", "prepare", *args]),
                self.assertRaises(FileExistsError),
            ):
                fleet.main()
            self.assertEqual(manifest.read_text(), "incomplete\n")

    def test_scoring_keeps_the_pool_and_protects_previous_results(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pool = root / "pool.csv"
            pool.write_text("saved raw data\n")
            picks = {
                "target": "9CFN",
                "runner": "native",
                "top": [{"member": m} for m in fleet.MEMBERS],
            }
            mock = SimpleNamespace(result=lambda: {"metric": 0.5})
            with patch.object(score_fleet, "ProcessPoolExecutor") as ctor:
                submit = ctor.return_value.__enter__.return_value.submit
                submit.return_value = mock
                score_fleet.score_picks(root, root, root, root, picks, 1)
                self.assertEqual(submit.call_count, 5)
                self.assertEqual(pool.read_text(), "saved raw data\n")
                scores = (root / "scores.csv").read_bytes()
                with self.assertRaises(FileExistsError):
                    score_fleet.score_picks(root, root, root, root, picks, 1)
                self.assertEqual(submit.call_count, 5)
                self.assertEqual((root / "scores.csv").read_bytes(), scores)

    def test_fleet_screen_replays_fixed_ranks_after_failures(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            out = root / "screen"
            target = root / "9CFN"
            target.mkdir()
            rows = []
            for m in fleet.MEMBERS:
                model = target / m
                model.write_text(m)
                rows.append({"member": m, "model": m, "sha256": rp.digest(model)})
            record = {"top": rows}
            path = target / "selected.json"
            path.write_text(json.dumps(record))
            with patch.object(fleet, "select", return_value=record):
                pools = screen_fleet.frozen(root, root, "release", ["9CFN"])
                path.write_text("{}")
                with self.assertRaisesRegex(ValueError, "selection changed"):
                    screen_fleet.frozen(root, root, "release", ["9CFN"])

            def attempt(raw: Path, dest: Path, guarded: bool, length: int) -> panel.Row:
                final = dest / "final.pdb"
                final.write_bytes(raw.read_bytes())
                rank = int(dest.name[:2])
                return {
                    "status": "ok",
                    "sha256": rp.digest(final),
                    "hydrogen_seed": 101,
                    "use_cuda": True,
                    "reuse_hydrogens": True,
                    "reused": guarded,
                    "drift": 0.2,
                    **dict.fromkeys(rp.DEFECTS, 0),
                    "bonds": int(rank == 1 or (rank == 2 and not guarded)),
                }

            with (
                patch.object(
                    screen_fleet,
                    "ProcessPoolExecutor",
                    return_value=ThreadPoolExecutor(2),
                ),
                patch.object(rp, "tools", return_value=attempt) as setup,
            ):
                result = screen_fleet.screen(root, out, pools, 2, verify_only=False)
            setup.assert_called_with(
                HERE.parents[3], 101, cuda=True, placement_mode="reuse"
            )
            top = result["9CFN"]["top"]
            self.assertEqual([r["rank"] for r in top], [2, 3, 4, 5])
            self.assertEqual(top[0]["variant"], "guarded")
            self.assertEqual(len(result["9CFN"]["attempts"]), 7)
            self.assertEqual(
                screen_fleet.screen(root, out, pools, 1, verify_only=True), result
            )
            with self.assertRaises(FileExistsError):
                screen_fleet.screen(root, out, pools, 1, verify_only=False)
            (out / "selected.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "records changed"):
                screen_fleet.screen(root, out, pools, 1, verify_only=True)

    def test_screen_rejects_additional_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            (out / "9CFN/06-standard").mkdir(parents=True)
            (out / "9CFN/06-standard/result.json").write_text("{}")
            record = {
                "attempts": [],
                "use_cuda": True,
                "reuse_hydrogens": True,
                "hydrogen_seed": 101,
            }
            with (
                patch.object(rp, "_one_target", return_value=record),
                self.assertRaisesRegex(ValueError, "extra attempts"),
            ):
                screen_fleet.screen(out, out, {"9CFN": []}, 1, verify_only=True)

    def test_batched_fleet_records(self) -> None:
        baseline = fleet_summary.read(HERE / "fleet_results.csv")
        repeat = fleet_summary.read(HERE / "fleet_batch.csv")
        usual = fleet_summary.read(HERE / "fleet_default.csv")
        for trial in (repeat, usual):
            self.assertEqual(trial["native"], baseline["native"])
        repeated = fleet_summary.table(HERE / "fleet_repeat.csv")
        self.assertCountEqual(
            [(r["target"], r["runner"]) for r in repeated],
            [(n, a) for n in panel.PANEL for a in fleet_summary.ARMS],
        )
        for r in repeated:
            self.assertTrue(0 <= int(r["same_draws"]) <= int(r["same_plddt"]) <= 75)
            self.assertTrue(0 <= int(r["same_selected_ids"]) <= 5)
            self.assertEqual(r["reuse"], str(r["runner"] == "native"))
            if r["reuse"] == "True":
                self.assertEqual((r["same_draws"], r["same_selected_ids"]), ("75", "5"))

    def test_stage_totals_distinguish_first_choice_from_first_attempt(self) -> None:
        times = fleet_summary.table(HERE / "fleet_stage_times.csv")
        screen = fleet_summary.table(HERE / "fleet_screen.csv")
        keys = [(r["runner"], r["cache"]) for r in times]
        self.assertCountEqual(
            keys, [("native", "na"), ("release", "clear"), ("release", "keep")]
        )
        self.assertEqual(len(screen), len(times) * len(panel.PANEL))
        for timing in times:
            self.assertAlmostEqual(
                float(timing["sum_s"]),
                float(timing["inference_s"]) + float(timing["cleanup_s"]),
            )
            group = [
                r for r in screen if all(r[k] == timing[k] for k in ("runner", "cache"))
            ]
            self.assertCountEqual((r["target"] for r in group), panel.PANEL.keys())
            for r in group:
                self.assertTrue(
                    0 <= int(r["passed_without_retry"]) <= int(r["passed"]) <= 5
                )
                self.assertEqual(
                    int(r["attempts"]) + int(r["passed_without_retry"]), 10
                )
                self.assertIn(r["first_rank_passed"], ("0", "1"))
                self.assertTrue(
                    int(r["first_rank_passed"])
                    <= int(r["passed"])
                    <= 4 + int(r["first_rank_passed"])
                )
            for k in (
                "attempts",
                "passed_without_retry",
                "passed",
                "first_rank_passed",
            ):
                self.assertEqual(sum(int(r[k]) for r in group), int(timing[k]))
            self.assertEqual(
                sum(r["passed"] == "5" for r in group), int(timing["all_five_passed"])
            )

    def test_fresh_seed_sets_cover_only_repeated_losses(self) -> None:
        start = fleet_summary.read(HERE / "fleet_results.csv")
        repeat = fleet_summary.read(HERE / "fleet_batch.csv")
        limits = {"best5_tm": 0.05, "best5_lddt": 0.05, "top1_tm": 0.10}
        cases = [
            n
            for n in panel.PANEL
            if any(
                all(
                    a["release"][n][k] - a["native"][n][k] >= v - 1e-12
                    for a in (start, repeat)
                )
                for k, v in limits.items()
            )
        ]
        rows = fleet_summary.table(HERE / "fleet_fresh.csv")
        self.assertCountEqual(
            [(r["target"], int(r["first_seed"]), r["runner"]) for r in rows],
            [(n, s, a) for n in cases for s in (201, 301) for a in fleet_summary.ARMS],
        )
        for r in rows:
            self.assertEqual(tuple(r), ("first_seed", *fleet_summary.COLUMNS))
            self.assertTrue(0 <= float(r["top1_tm"]) <= float(r["best5_tm"]) <= 1)
            self.assertTrue(0 <= float(r["best5_lddt"]) <= 1)

    def test_ship_once_per_member(self) -> None:
        rows = [
            {"member": m, "seed": s, "index": k, "plddt": 85.0 - i, "ranking": k}
            for i, m in enumerate(fleet.MEMBERS)
            for s in fleet.SEEDS
            for k in range(5)
        ]
        rows[-1]["plddt"] = 95.0
        picks = fleet.ship(rows[::-1])
        self.assertEqual(picks[0], rows[-1])
        self.assertEqual([r["member"] for r in picks[1:]], list(fleet.MEMBERS[:-1]))
        self.assertTrue(all((r["seed"], r["index"]) == (101, 0) for r in picks[1:]))
        for invalid in (
            rows[:-1],
            [*rows[:-1], rows[0]],
            [*rows, {**rows[0], "member": "unknown"}],
        ):
            with self.assertRaisesRegex(ValueError, "75"):
                fleet.ship(invalid)
        rows[0]["plddt"] = float("nan")
        with self.assertRaisesRegex(ValueError, "pLDDT"):
            fleet.ship(rows)

    def test_release_checks_each_draw(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.synthetic(root)
            for member in fleet.MEMBERS:
                for seed in fleet.SEEDS:
                    d = root / member / f"TEST/seed_{seed}/predictions"
                    d.mkdir(parents=True)
                    for k in range(5):
                        (d / f"TEST_seed_{seed}_sample_{k}.cif").write_text(
                            f"model {member} {seed} {k}\n"
                        )
                        (
                            d / f"TEST_seed_{seed}_summary_confidence_sample_{k}.json"
                        ).write_text(json.dumps({"plddt": 65 + k, "ranking_score": -k}))
            pick = fleet.select(root, root, "TEST", "release")
            self.assertTrue(
                all(r["index"] == 4 and r["seed"] == 101 for r in pick["top"])
            )
            (root / "selected.json").write_text(json.dumps(pick))

            class Metric(float):
                is_ok = True

            metric = SimpleNamespace(
                tm=Metric(0.8),
                tm_seqid=Metric(1),
                n_model_res=2,
                n_model_chains=1,
                n_ref_chains=1,
                identity=1.0,
                coverage=1.0,
            )
            fake = SimpleNamespace(
                __file__=str(root / "benchmark/scoring/score.py"),
                score_pair=lambda *args, **kwargs: metric,
            )
            ref = {
                "path": "msa",
                "sha256": hashlib.sha256((root / "msa").read_bytes()).hexdigest(),
            }
            with (
                patch.dict(panel.PANEL["TEST"], {"reference": ref}),
                patch.object(importlib, "import_module", return_value=fake),
                patch.object(sys, "path", sys.path.copy()),
            ):
                pool = fleet_pool.measure(root, root, root, root, "TEST", "release")
            self.assertEqual(len(pool), 75)
            self.assertEqual(sum(r["rank"] > 0 for r in pool), 5)
            loser = root / "PDB-1/TEST/seed_103/predictions/TEST_seed_103_sample_0.cif"
            loser.write_text("changed")
            with self.assertRaisesRegex(ValueError, "changed"):
                score_fleet.evaluate(
                    root, root, root, root, root / "scores", "TEST", "release", 1
                )
            self.assertFalse((root / "scores").exists())

    def test_native_rechecks_the_seed_job(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.synthetic(root)
            for member in fleet.MEMBERS:
                fleet.prepare(root, root / member, "TEST", member)
                for seed in fleet.SEEDS:
                    base = root / member / f"TEST_{seed}"
                    lines = ["seed,sample,ranking_score"]
                    for k in range(5):
                        model = f"a\nb\nc\n{member} {seed} {k}\n"
                        (base / f"fold_sample{k}.cif").write_text(model)
                        (base / f"fold_sample{k}_summary_confidences.json").write_text(
                            json.dumps({"mean_plddt": 80 - k})
                        )
                        if k == 4:
                            (base / "fold.cif").write_text(model)
                        lines.append(f"{seed},{k},{k / 10}")
                    (base / "fold_ranking_scores.csv").write_text(
                        "\n".join(lines) + "\n"
                    )
            picks = fleet.select(root, root, "TEST", "native")
            self.assertTrue(
                all(
                    not r["pick"] and r["seed"] == 101 and r["index"] == 0
                    for r in picks["top"]
                )
            )
            (root / "PDB-2/TEST_103/input.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "input changed"):
                fleet.select(root, root, "TEST", "native")

    def test_aggregation_keeps_fallbacks_and_distinct_winners(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pool = []
            five = []
            for rank, member in enumerate(fleet.MEMBERS, 1):
                for seed in fleet.SEEDS:
                    for k in range(5):
                        row = {
                            "target": "9CFN",
                            "runner": "native",
                            "member": member,
                            "seed": seed,
                            "sample": k,
                            "plddt": 95 - rank,
                            "rank": rank if (seed, k) == (101, 0) else 0,
                            "raw_tm": 0.95 if k == 3 else rank / 10,
                        }
                        pool.append(row)
                        if row["rank"]:
                            five.append(
                                {
                                    **row,
                                    "relax_status": "openmm_failed"
                                    if rank == 5
                                    else "ok",
                                    "raw_lddt_ost": 0.4,
                                    "raw_gdtts_ost": 0.4,
                                    "raw_rmsd_allatom_kabsch": 3.0,
                                    "relaxed_tm": rank / 10,
                                    "relaxed_lddt_ost": 0.7 - rank / 10,
                                    "relaxed_gdtts_ost": 0.55,
                                    "relaxed_rmsd_allatom_kabsch": 6 - rank,
                                }
                            )
            for path, rows in (("pool.csv", pool), ("scores.csv", five)):
                with (root / path).open("w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows[::-1])
            result = fleet_summary.combine(root, "9CFN", "native")
            self.assertEqual(result["best5_tm"], 0.5)
            self.assertEqual(result["top1_tm"], 0.1)
            self.assertEqual(result["best75_tm_raw"], 0.95)
            self.assertEqual(result["best5_lddt"], 0.6)
            self.assertEqual(result["best5_rmsd"], 1)
            self.assertEqual(result["fallbacks"], 1)
            self.assertEqual(result["tied_members"], 5)
            pool_file = root / "pool.csv"
            original = pool_file.read_text()
            pool_file.write_text(
                original.split("\n", 1)[0] + "\n" + original.split("\n", 2)[2]
            )
            with self.assertRaisesRegex(ValueError, "75"):
                fleet_summary.combine(root, "9CFN", "native")
            pool_file.write_text(original)
            other = root / "scores.csv"
            other.write_text(other.read_text().replace("openmm_failed", "no_stats"))
            with self.assertRaisesRegex(ValueError, "relaxation"):
                fleet_summary.combine(root, "9CFN", "native")

    def test_missing_metric_fails(self) -> None:
        class Metric(float):
            is_ok = True

        record = SimpleNamespace(
            tm_seqid=Metric(1),
            n_model_res=panel.PANEL["9CFN"]["length"],
            n_model_chains=1,
            n_ref_chains=1,
            identity=1.0,
            coverage=0.95,
            **{k: Metric(0.7) for k in score_fleet.KEYS},
        )
        self.assertEqual(score_fleet.scores(record, "9CFN")["lddt_ost"], 0.7)
        record.lddt_ost = SimpleNamespace(is_ok=False)
        with self.assertRaisesRegex(ValueError, "lddt_ost"):
            score_fleet.scores(record, "9CFN")


if __name__ == "__main__":
    unittest.main()
