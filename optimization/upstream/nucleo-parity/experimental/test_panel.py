"""Offline checks for the compact native RNA benchmark."""

from __future__ import annotations

import gzip
import hashlib
import json
import random
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import panel
import relax_panel
import score_panel
import summary


class PanelTests(unittest.TestCase):
    def setUp(self) -> None:
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.work = self.root / "run"
        self.msa = self.root / "query.a3m"
        self.msa.write_bytes(b">query\nACG\n")
        template = self.root / "frames.csv.gz"
        template.write_bytes(
            gzip.compress(
                b"ID,resname,x_1,y_1,z_1\nA_1,A,0,0,0\nA_2,C,,,\nA_3,G,5,0,0\n"
            )
        )

        def file(path: Path) -> dict[str, str]:
            return {
                "path": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }

        spec = {
            "length": 3,
            "msa": file(self.msa),
            "template": file(template),
            "slots": [1],
            "positions": [2],
        }
        rows = [
            {"resname": base, "x_1": x, "y_1": "0", "z_1": "0"}
            for base, x in zip("ACG", ("0", "", "5"), strict=True)
        ]
        block = {"templates": [{"chain": "A", "text": panel.frame(rows, 1, 2)}]}
        spec["block_sha256"] = hashlib.sha256(json.dumps(block).encode()).hexdigest()
        mock = patch.dict(panel.PANEL, {"example": spec})
        mock.start()
        self.addCleanup(mock.stop)

    def fake_run(
        self, *, quick: bool = False, targets: tuple[str, ...] = ("example",)
    ) -> None:
        panel.prepare(self.root, self.work, list(targets), "matched", quick=quick)
        for folder in self.work.iterdir():
            if not folder.is_dir():
                continue
            seed = int(folder.name.split("_")[-1])
            ranks = ["seed,sample,ranking_score"]
            for i in range(5):
                ranks.append(f"{seed},{i},{i / 10}")
                # The default winner and the pooled winner deliberately differ.
                model = f"one\ntwo\nthree\noutput {seed} {i}\n"
                (folder / f"fold_sample{i}.cif").write_text(model)
                (folder / f"fold_sample{i}_summary_confidences.json").write_text(
                    '{"mean_plddt": 60}'
                )
                if i == 4:
                    (folder / "fold.cif").write_text(model)
            (folder / "fold_ranking_scores.csv").write_text("\n".join(ranks) + "\n")

    def test_slot_gaps_and_no_reference(self) -> None:
        job = panel.input_job(self.root, "example", True)
        text = job["nucleo"]["templates"][0]["text"]
        self.assertIn("ATOM  1 ", text)
        self.assertNotIn("ATOM  2 ", text)
        self.assertIn("ATOM  3 ", text)
        self.assertNotIn("nucleo", panel.input_job(self.root, "example", False))

    def test_release_input_uses_the_native_sequence_and_verified_paths(self) -> None:
        names = ["example"]
        (msa,) = panel.release_input(self.root, names, "msa")
        self.assertNotIn("conditioning", msa)
        chain = msa["sequences"][0]["rnaSequence"]
        self.assertEqual(
            chain,
            {"sequence": "ACG", "count": 1, "unpairedMsaPath": str(self.msa.resolve())},
        )
        (matched,) = panel.release_input(self.root, names, "matched")
        gate = matched.pop("conditioning")
        self.assertEqual(matched, msa)
        self.assertEqual(
            gate["template_csv_files"],
            {"A": str((self.root / "frames.csv.gz").resolve())},
        )
        self.assertEqual(
            (gate["template_gate"], gate["template_max_slots"]), ("eval", 4)
        )
        with self.assertRaises(ValueError):
            panel.release_input(self.root, names * 2, "matched")
        (self.root / "frames.csv.gz").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            panel.release_input(self.root, names, "matched")

    def test_release_input_omits_ineligible_templates_and_protects_existing_files(
        self,
    ) -> None:
        spec = {**panel.PANEL["example"], "slots": []}
        out = self.root / "release.json"
        with (
            patch.dict(panel.PANEL, {"other": spec}),
            patch.object(
                sys,
                "argv",
                [
                    "panel.py",
                    "release-input",
                    "--features",
                    str(self.root),
                    "--mode",
                    "matched",
                    "--out",
                    str(out),
                    "other",
                    "example",
                ],
            ),
        ):
            panel.main()
            before = out.read_bytes()
            data = json.loads(before)
            self.assertEqual([j["name"] for j in data], ["other", "example"])
            self.assertNotIn("conditioning", data[0])
            self.assertIn("conditioning", data[1])
            with self.assertRaises(FileExistsError):
                panel.main()
            self.assertEqual(before, out.read_bytes())

    def test_reject_changed_files_and_existing_destinations(self) -> None:
        panel.prepare(self.root, self.work, ["example"], "msa")
        with self.assertRaises(FileExistsError):
            panel.prepare(self.root, self.work, ["example"], "matched")
        self.msa.write_text(">query\nGGG\n")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            panel.input_job(self.root, "example", True)

    def test_selects_by_confidence_then_seed_and_index(self) -> None:
        self.fake_run()
        rows = panel.select(self.work)["choices"]["example"]
        self.assertEqual(
            [(r["seed"], r["index"]) for r in rows["top"]], [(101, i) for i in range(5)]
        )
        self.assertEqual(
            [(r["seed"], r["index"]) for r in rows["defaults"]],
            [(s, 4) for s in panel.SEEDS],
        )
        src = self.work / "example_101/fold_sample3_summary_confidences.json"
        src.write_text('{"mean_plddt": 61}')
        self.assertEqual(
            panel.select(self.work)["choices"]["example"]["top"][0]["index"], 3
        )
        src.write_text('{"mean_plddt": NaN}')
        with self.assertRaisesRegex(ValueError, "invalid output"):
            panel.select(self.work)

    def test_single_seed_run_cannot_be_reported_as_a_full_run(self) -> None:
        self.fake_run(quick=True)
        self.assertEqual(len((self.work / "batch.txt").read_text().splitlines()), 1)
        pick = panel.select(self.work)
        self.assertTrue(pick["quick"])
        self.assertEqual(len(pick["choices"]["example"]["top"]), 5)
        self.assertEqual(len(pick["choices"]["example"]["defaults"]), 1)
        path = self.work / "panel-run.json"
        run = json.loads(path.read_bytes())
        del run["quick"]
        path.write_text(json.dumps(run))
        with self.assertRaisesRegex(ValueError, "number of seeds"):
            panel.select(self.work)

    def test_parallel_targets_replay_in_order(self) -> None:
        panel.PANEL["other"] = panel.PANEL["example"].copy()
        self.fake_run(quick=True, targets=("other", "example"))
        (self.work / "selected.json").write_text(json.dumps(panel.select(self.work)))
        out = self.root / "relaxed"
        with self.assertRaisesRegex(ValueError, "workers"):
            relax_panel.screen(self.work, out, workers=0)
        result = relax_panel.screen(
            self.work, out, lambda *args: {"status": "openmm_failed"}, workers=2
        )
        self.assertEqual(list(result["choices"]), ["other", "example"])
        self.assertEqual(relax_panel.screen(self.work, out), result)

    def test_parallel_ranks_stop_at_the_same_choice_even_out_of_order(self) -> None:
        panel.PANEL["other"] = panel.PANEL["example"].copy()
        self.fake_run(targets=("other", "example"))
        raw, pools = panel.ranked(self.work)
        (self.work / "selected.json").write_text(json.dumps(raw))
        out = self.root / "parallel"
        later = Event()

        def attempt(raw: Path, folder: Path, guarded: bool, length: int) -> panel.Row:
            rank = int(folder.name[:2])
            if folder.parent.name == "other":
                return {"status": "openmm_failed"}
            if folder.parent.parent == out:
                if rank == 1:
                    self.assertTrue(later.wait(5))
                if rank == 2:
                    later.set()
            if rank in (2, 3, 7) or (rank == 5 and not guarded):
                return {"status": "openmm_failed"}
            final = folder / "final.pdb"
            final.write_bytes(raw.read_bytes())
            return {
                "status": "ok",
                "sha256": relax_panel.digest(final),
                "drift": 0.1,
                **dict.fromkeys(relax_panel.DEFECTS, 0),
            }

        expected = relax_panel.screen(self.work, self.root / "serial", attempt)
        with ThreadPoolExecutor(max_workers=4) as pool:
            relax_panel._dispatch(self.work, out, pools, attempt, pool, 4)
        (out / "selected.json").write_text(json.dumps(expected))
        self.assertEqual(relax_panel.screen(self.work, out), expected)
        self.assertEqual(len(list((out / "other").iterdir())), 50)
        self.assertEqual(
            [r["rank"] for r in expected["choices"]["example"]["top"]], [1, 4, 5, 6, 8]
        )
        self.assertFalse((out / "example/09-standard").exists())

    def test_seeded_placement_only_reuses_the_immediate_matching_input(self) -> None:
        placement = relax_panel.RetryPlacement(101)
        calls: list[float] = []

        def make() -> object:
            calls.append(random.random())
            return object()

        state = random.getstate()
        initial = placement(self.msa, False, make)
        self.assertIs(initial, placement(self.msa, True, make))
        self.assertTrue(placement.reused)
        self.assertIsNot(initial, placement(self.msa, True, make))
        self.assertFalse(placement.reused)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], calls[1])
        self.assertEqual(state, random.getstate())
        placement(self.msa, False, make)
        self.msa.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "another input"):
            placement(self.msa, True, make)
        self.assertIsNone(placement.pending)

    def test_failed_placement_drops_the_previous_input_and_restores_random_state(
        self,
    ) -> None:
        placement = relax_panel.RetryPlacement(101)
        placement(self.msa, False, object)
        state = random.getstate()

        def fail() -> object:
            random.random()
            raise RuntimeError("placement failed")

        with self.assertRaisesRegex(RuntimeError, "placement failed"):
            placement(self.msa, False, fail)
        self.assertIsNone(placement.pending)
        self.assertEqual(state, random.getstate())
        placement(self.msa, True, object)
        self.assertFalse(placement.reused)

    def test_cpu_reuse_replays_and_rejects_an_unseeded_retry(self) -> None:
        self.fake_run(quick=True)
        (self.work / "selected.json").write_text(json.dumps(panel.select(self.work)))
        out = self.root / "screened"
        with (
            patch.object(
                sys,
                "argv",
                [
                    "relax_panel.py",
                    str(self.work),
                    "--out",
                    str(out),
                    "--reuse-hydrogens",
                ],
            ),
            patch.object(sys, "stderr"),
            self.assertRaises(SystemExit) as err,
        ):
            relax_panel.main()
        self.assertEqual(err.exception.code, 2)
        self.assertFalse(out.exists())

        def attempt(raw: Path, folder: Path, guarded: bool, length: int) -> panel.Row:
            return {
                "status": "openmm_failed",
                "reuse_hydrogens": True,
                "hydrogen_seed": 101,
                "reused": guarded,
            }

        with patch.object(relax_panel, "tools", return_value=attempt) as setup:
            result = relax_panel.screen(
                self.work, out, relax_panel.SeededWorker(self.root, 101, False)
            )
        setup.assert_called_once_with(
            self.root, 101, cuda=False, placement_mode="reuse"
        )
        self.assertNotIn("use_cuda", result["choices"]["example"])
        self.assertTrue(result["choices"]["example"]["reuse_hydrogens"])
        self.assertEqual(relax_panel.screen(self.work, out), result)

    def test_controls_select_the_documented_workers(self) -> None:
        self.fake_run(quick=True)
        (self.work / "selected.json").write_text(json.dumps(panel.select(self.work)))
        for label, placement in (("fresh", "fresh"), ("by-target", "reuse")):
            out = self.root / label
            with (
                patch.object(
                    sys,
                    "argv",
                    [
                        "relax_panel.py",
                        str(self.work),
                        "--nucleo",
                        str(self.root),
                        "--out",
                        str(out),
                        "--control",
                        label,
                        "--workers",
                        "2",
                        "--hydrogen-seed",
                        "101",
                    ],
                ),
                patch.dict("os.environ"),
                patch.object(
                    relax_panel, "screen", return_value={"choices": {}}
                ) as screen,
            ):
                relax_panel.main()
            worker = screen.call_args.args[2]
            self.assertIsInstance(worker, relax_panel.SeededWorker)
            self.assertEqual(worker.control, label)
            self.assertEqual(screen.call_args.kwargs, {"workers": 2})
            with patch.object(
                relax_panel,
                "tools",
                return_value=lambda *args: {"status": "openmm_failed"},
            ) as setup:
                relax_panel.screen(self.work, out, worker)
            setup.assert_called_once_with(
                self.root.resolve(), 101, cuda=False, placement_mode=placement
            )

    def test_replay_rejects_a_spurious_reuse_or_mixed_seed(self) -> None:
        self.fake_run()
        (self.work / "selected.json").write_text(json.dumps(panel.select(self.work)))
        out = self.root / "screened"

        def attempt(raw: Path, folder: Path, guarded: bool, length: int) -> panel.Row:
            return {
                "status": "openmm_failed",
                "use_cuda": True,
                "hydrogen_seed": 101,
                "reuse_hydrogens": True,
                "reused": guarded,
            }

        result = relax_panel.screen(self.work, out, attempt)
        self.assertTrue(result["choices"]["example"]["reuse_hydrogens"])
        self.assertEqual(relax_panel.screen(self.work, out), result)
        path = out / "example/01-standard/result.json"
        info = json.loads(path.read_bytes())
        for key, value in [
            ("reused", True),
            ("hydrogen_seed", 102),
            ("use_cuda", False),
        ]:
            path.write_text(json.dumps({**info, key: value}))
            with self.assertRaisesRegex(ValueError, "hydrogen retry|mixed OpenMM"):
                relax_panel.screen(self.work, out)

    def test_read_release_without_loading_a_model(self) -> None:
        seed = self.root / "out/example/seed_101/predictions"
        seed.mkdir(parents=True)
        for i in range(5):
            (seed / f"example_seed_101_sample_{i}.cif").write_text(f"data_{i}\n")
            scores = {"plddt": 60 + i, "ranking_score": -i}
            (seed / f"example_seed_101_summary_confidence_sample_{i}.json").write_text(
                json.dumps(scores)
            )
        src = self.root / "out"

        def prepare(roots: list[Path]) -> None:
            panel.prepare_release(roots, self.work, ["example"], "msa", quick=True)

        with self.assertRaisesRegex(ValueError, "one release"):
            prepare([src, src])
        extra = seed / "unrelated.cif"
        extra.write_text("data_extra")
        with self.assertRaisesRegex(ValueError, "five release"):
            prepare([src])
        extra.unlink()
        prepare([src])
        selection = panel.select(self.work)
        self.assertEqual(selection["runner"], "release")
        self.assertTrue(selection["quick"])
        choices = selection["choices"]["example"]
        self.assertEqual([r["index"] for r in choices["top"]], [4, 3, 2, 1, 0])
        self.assertEqual([r["index"] for r in choices["defaults"]], [0])
        (self.work / "selected.json").write_text(json.dumps(selection))
        result = relax_panel.screen(
            self.work, self.root / "screened", lambda *args: {"status": "openmm_failed"}
        )
        self.assertEqual(result["runner"], "release")
        for file in (
            seed / "example_seed_101_sample_1.cif",
            seed / "example_seed_101_summary_confidence_sample_0.json",
        ):
            body = file.read_bytes()
            file.write_bytes(body + b" ")
            with self.assertRaisesRegex(ValueError, "release files changed"):
                panel.select(self.work)
            file.write_bytes(body)

    def test_geometry_requires_motion_and_every_check(self) -> None:
        record = dict.fromkeys(relax_panel.DEFECTS, 0)
        for drift in (0.01, 1.0):
            self.assertTrue(relax_panel.passes(dict(record, status="ok", drift=drift)))
        for drift in (0, 0.009, 1.001):
            self.assertFalse(relax_panel.passes(dict(record, status="ok", drift=drift)))
        for key in record:
            self.assertFalse(
                relax_panel.passes({**record, "status": "ok", "drift": 0.2, key: 1})
            )
        for change in ({"clashes": -1}, {"inversions": None}, {"drift": float("nan")}):
            with self.assertRaises(ValueError):
                relax_panel.passes({**record, "status": "ok", "drift": 0.2, **change})

    def test_only_geometry_failures_allow_retries(self) -> None:
        for msg in ("coordinate is NaN", "nan_init: bad coordinates"):
            self.assertTrue(relax_panel.failed_geometry(msg, cuda=False))
        for failure in (
            None,
            "timeout",
            "Failed to initialize CUDA",
            "unknown platform",
        ):
            self.assertFalse(relax_panel.failed_geometry(failure, cuda=True))
        error = "rc=2: FAILED: nonfinite final energy on CUDA"
        self.assertTrue(relax_panel.failed_geometry(error, cuda=True))
        self.assertFalse(relax_panel.failed_geometry(error, cuda=False))

    def test_seed_requires_a_compatible_worker(self) -> None:
        with (
            patch.object(sys, "path", sys.path.copy()),
            patch("relax_panel.importlib.import_module") as load,
        ):
            load.return_value.__file__ = str(self.root / "runner/postprocess.py")
            load.return_value._run_openmm = lambda: None
            with self.assertRaisesRegex(ValueError, "hydrogen-seed"):
                relax_panel.tools(self.root, 101)
            with self.assertRaisesRegex(ValueError, "cuda"):
                relax_panel.tools(self.root, cuda=True)

    def test_gpu_attempts_have_their_own_label_and_cannot_mix_with_cpu(self) -> None:
        self.fake_run()
        (self.work / "selected.json").write_text(json.dumps(panel.select(self.work)))
        out = self.root / "gpu"
        relax_panel.screen(
            self.work, out, lambda *args: {"status": "openmm_failed", "use_cuda": True}
        )
        panel.PANEL["example"]["reference"] = panel.PANEL["example"]["msa"]
        with (
            patch.object(sys, "path", sys.path.copy()),
            patch("score_panel.importlib.import_module") as load,
        ):
            load.return_value.__file__ = str(self.root / "benchmark/scoring/score.py")
            row = score_panel.evaluate(self.work, self.root, relaxed=out)[0]
            self.assertIn("_relaxed_cuda_", row["condition"])
        check = out / "example/02-standard/result.json"
        data = json.loads(check.read_bytes())
        del data["use_cuda"]
        check.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "mixed OpenMM"):
            relax_panel.screen(self.work, out)

    def test_retry_before_next_rank_and_verify_receipts(self) -> None:
        self.fake_run()
        (self.work / "selected.json").write_text(json.dumps(panel.select(self.work)))
        out = self.root / "relaxed"
        calls = []

        def trial(
            raw: Path, folder: Path, guarded: bool, length: int
        ) -> relax_panel.Row:
            self.assertEqual(length, 3)
            calls.append(folder.name)
            if folder.name == "02-standard":
                return {"status": "openmm_failed"}
            data = raw.read_bytes()
            (folder / "final.pdb").write_bytes(data)
            return {
                "status": "ok",
                "drift": 0.1,
                "bonds": 0,
                "angles": 0,
                "clashes": int(folder.name.startswith("03-")),
                "inversions": int(folder.name == "01-standard"),
                "sha256": hashlib.sha256(data).hexdigest(),
            }

        screen = relax_panel.screen(self.work, out, trial)
        kept = screen["choices"]["example"]["top"]
        self.assertEqual([r["rank"] for r in kept], [1, 2, 4, 5, 6])
        self.assertEqual(
            calls,
            [
                "01-standard",
                "01-guarded",
                "02-standard",
                "02-guarded",
                "03-standard",
                "03-guarded",
                "04-standard",
                "05-standard",
                "06-standard",
            ],
        )
        self.assertEqual(relax_panel.screen(self.work, out), screen)
        with self.assertRaises(FileExistsError):
            relax_panel.screen(self.work, out, trial)
        (out / kept[-1]["model"]).write_text("changed")
        with self.assertRaisesRegex(ValueError, "relaxed model changed"):
            relax_panel.screen(self.work, out)

    def test_exhausted_pool_preserves_missing_results(self) -> None:
        self.fake_run(quick=True)
        (self.work / "selected.json").write_text(json.dumps(panel.select(self.work)))
        out = self.root / "relaxed"
        result = relax_panel.screen(
            self.work, out, lambda *args: {"status": "openmm_failed"}
        )
        self.assertEqual(len(result["choices"]["example"]["attempts"]), 10)
        self.assertEqual(result["choices"]["example"]["top"], [])
        panel.PANEL["example"]["reference"] = panel.PANEL["example"]["msa"]
        with (
            patch.object(sys, "path", sys.path.copy()),
            patch("score_panel.importlib.import_module") as load,
        ):
            scorer = load.return_value
            scorer.__file__ = str(self.root / "benchmark/scoring/score.py")
            row = score_panel.evaluate(self.work, self.root, relaxed=out)[0]
            self.assertEqual(row["kept"], 0)
            self.assertEqual(row["condition"], "quick_relaxed_template")
            self.assertNotIn("best_tm", row)
            self.assertNotIn("default_tm", row)
            scorer.score_pair.assert_not_called()
        proof = out / "example/02-guarded/result.json"
        proof.write_text(proof.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "geometry records changed"):
            relax_panel.screen(self.work, out)

    def test_refuses_wrong_arm_or_seed(self) -> None:
        self.fake_run()
        path = self.work / "panel-run.json"
        run = json.loads(path.read_bytes())
        run["mode"] = "msa"
        path.write_text(json.dumps(run))
        with self.assertRaisesRegex(ValueError, "unexpected template"):
            panel.select(self.work)
        run["mode"] = "matched"
        path.write_text(json.dumps(run))
        ranks = self.work / "example_101/fold_ranking_scores.csv"
        ranks.write_text(ranks.read_text().replace("101,1", "109,1"))
        with self.assertRaisesRegex(ValueError, "expected five"):
            panel.select(self.work)

    def test_public_records_cover_all_targets(self) -> None:
        original = summary.read(HERE / "baseline.csv")
        current = summary.read(HERE / "faster.csv", layout="faster")
        repeat = summary.read(HERE / "repeat.csv", layout="repeat")
        self.assertEqual(len(repeat), len(summary.TARGETS))
        self.assertEqual(set(summary.TARGETS), set(panel.PANEL) - {"example"})
        for n in summary.TARGETS:
            self.assertEqual(len(panel.PANEL[n]["slots"]), summary.SLOTS.get(n, 0))
            self.assertEqual(current[n, "faster_msa"], original[n, "native_msa"])

    def test_geometry_table_matches_its_ranks_and_attempts(self) -> None:
        source = HERE / "screen.csv"
        self.assertEqual(summary.screened(source)["native"]["kept"], 75)
        dest = self.root / "screen.csv"
        for changed in ("1 2 3 4 5", "1 1 3 4 6", "0 2 3 4 6"):
            dest.write_text(source.read_text().replace("1 2 3 4 6", changed, 1))
            with self.assertRaisesRegex(ValueError, "rank counts"):
                summary.screened(dest)

    def test_seeded_screen_checks_pairs_counts_and_scores(self) -> None:
        times = HERE / "cleanup_times.csv"
        scores = HERE / "platforms.csv"
        data = summary.platforms(scores, times)
        self.assertEqual(len(data), 4)
        for runner in ("native", "release"):
            self.assertEqual(data[runner, "cpu"]["shared"], 75)
            self.assertLessEqual(data[runner, "cuda"]["same_first"], 15)
        copy = self.root / "platforms.csv"
        for src in (scores, times):
            a, b = (copy, times) if src == scores else (scores, copy)
            lines = src.read_text().splitlines()
            for rows in (lines[:-1], [*lines, lines[-1]]):
                copy.write_text("\n".join(rows))
                with self.assertRaises(ValueError):
                    summary.platforms(a, b)
            fields = lines[0].split(",")
            bad = (
                {
                    "ranks": "1 1 3 4 5",
                    "attempts": "99",
                    "failures": "-1",
                    "best_tm": "nan",
                }
                if src == scores
                else {"seconds": "inf", "workers": "0"}
            )
            for field, value in bad.items():
                row = lines[1].split(",")
                row[fields.index(field)] = value
                copy.write_text("\n".join([lines[0], ",".join(row), *lines[2:]]))
                with self.assertRaises(ValueError):
                    summary.platforms(a, b)

    def test_retry_screens_reconcile_reuse_and_worker_counts(self) -> None:
        scores = HERE / "retries.csv"
        times = HERE / "retry_times.csv"
        runs = summary.platforms(scores, times, retries=True)
        self.assertEqual(len(runs), 2 * len(summary.RETRIES))
        for runner in ("native", "release"):
            self.assertEqual(runs[runner, "cuda_fresh"]["reused"], 0)
            for method, (_, control) in summary.RETRIES.items():
                if control == method:
                    self.assertEqual(runs[runner, method]["shared"], 75)
                else:
                    self.assertGreater(runs[runner, method]["reused"], 0)
        for src, method, field, value in [
            (scores, "cuda_fresh", "reused", "1"),
            (scores, "cpu_parallel", "reused", "-1"),
            (scores, "cpu_serial", "reused", "26"),
            (scores, "cuda_parallel", "method", "cuda_other"),
            (times, "cuda_parallel", "workers", "1"),
            (times, "cuda_serial", "seconds", "nan"),
        ]:
            copy = self.root / src.name
            lines = src.read_text().splitlines()
            fields = lines[0].split(",")
            idx = next(i for i, line in enumerate(lines) if method in line)
            row = lines[idx].split(",")
            row[fields.index(field)] = value
            lines[idx] = ",".join(row)
            copy.write_text("\n".join(lines))
            with self.assertRaises(ValueError):
                summary.platforms(
                    copy if src == scores else scores,
                    copy if src == times else times,
                    retries=True,
                )

    def test_single_batch_requires_whole_timings_and_paired_choices(self) -> None:
        scores = HERE / "batch.csv"
        times = HERE / "batch_times.csv"
        measured, results = summary.direct(scores, times)
        self.assertEqual(set(measured), {"native", "release"})
        self.assertEqual(len(results), 2 * len(summary.TARGETS))
        for metric in summary.SCREEN_METRICS:
            gaps = summary.paired_gaps(results, metric)
            self.assertAlmostEqual(
                sum(gaps.values()) / len(summary.TARGETS),
                measured["native"][metric] - measured["release"][metric],
            )
        for row in measured.values():
            self.assertGreater(row["wall_s"], row["inference_s"] + row["cleanup_s"])
            self.assertGreaterEqual(row["attempts"], 75)
            self.assertLessEqual(row["shared"], 75)
        for src, field, value in (
            (times, "workers", "1"),
            (times, "wall_s", "0.1"),
            (times, "inference_s", "nan"),
            (scores, "same_raw", "26"),
            (scores, "same_first", "2"),
            (scores, "shared", "6"),
            (scores, "ranks", "1 2 3 3 5"),
            (scores, "first_tm", "NaN"),
        ):
            edited = self.root / src.name
            lines = src.read_text().splitlines()
            data = lines[1].split(",")
            data[lines[0].split(",").index(field)] = value
            lines[1] = ",".join(data)
            edited.write_text("\n".join(lines))
            with self.subTest(field), self.assertRaises(ValueError):
                summary.direct(
                    edited if src == scores else scores,
                    edited if src == times else times,
                )
        for src in (scores, times):
            edited = self.root / src.name
            lines = src.read_text().splitlines()
            for extra in ([], [lines[-1], lines[-1]]):
                edited.write_text("\n".join(lines[:-1] + extra))
                with self.assertRaises(ValueError):
                    summary.direct(
                        edited if src == scores else scores,
                        edited if src == times else times,
                    )

    def test_timings_require_one_valid_pair_per_group(self) -> None:
        path = HERE / "timings.csv"
        native, release = summary.elapsed(path)
        self.assertAlmostEqual(native, 85.8469)
        self.assertAlmostEqual(release, 833.3535)
        lines = path.read_text().splitlines()
        copy = self.root / "timings.csv"
        for rows in (lines[:-1], [*lines[:2], *lines[1:]], [lines[0], *lines[:0:-1]]):
            copy.write_text("\n".join(rows))
            with self.assertRaises(ValueError):
                summary.elapsed(copy)
        copy.write_text(path.read_text().replace("15.8431", "nan"))
        with self.assertRaisesRegex(ValueError, "invalid elapsed"):
            summary.elapsed(copy)

    def test_tm_only_uses_official_switch_and_never_fills_missing_lddt(self) -> None:
        self.fake_run()
        (self.work / "selected.json").write_text(json.dumps(panel.select(self.work)))
        spec = panel.PANEL["example"]
        spec["reference"] = spec["msa"]

        class Metric(float):
            is_ok = True

        rec = SimpleNamespace(
            tm=Metric(0.5),
            tm_seqid=Metric(1),
            lddt_ost=SimpleNamespace(is_ok=False),
            n_model_res=3,
            n_model_chains=1,
            n_ref_chains=1,
            identity=1,
            coverage=1,
        )
        with (
            patch.object(sys, "path", sys.path.copy()),
            patch("score_panel.importlib.import_module") as load,
        ):
            scorer = load.return_value
            scorer.__file__ = str(self.root / "benchmark/scoring/score.py")
            scorer.score_pair.return_value = rec
            row = score_panel.evaluate(self.work, self.root, tm_only=True)[0]
            self.assertNotIn("best_lddt", row)
            self.assertEqual(row["best_tm"], "0.500000")
            self.assertEqual(scorer.score_pair.call_count, 9)
            for call in scorer.score_pair.call_args_list:
                self.assertTrue(call.kwargs["tm_only"])
            with self.assertRaisesRegex(ValueError, "incomplete benchmark"):
                score_panel.evaluate(self.work, self.root)
            rec.tm_seqid = Metric(0.5)
            with self.assertRaisesRegex(ValueError, "incomplete benchmark"):
                score_panel.evaluate(self.work, self.root, tm_only=True)


if __name__ == "__main__":
    unittest.main()
