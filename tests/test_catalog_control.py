import json
import copy
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import catalog_control as cc


PROJECT = Path(__file__).resolve().parents[1]
FIXTURE = PROJECT / "tests/fixtures/synthetic-catalog.json"


class CatalogControlTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "project"
        shutil.copytree(PROJECT / "config", self.root / "config")
        shutil.copytree(PROJECT / "instructions", self.root / "instructions")
        (self.root / "src").mkdir()
        self.source = FIXTURE.read_bytes()
        fixture_model = json.loads(self.source)["models"][0]
        configured = next(item for item in cc.config_data(self.root)["instructions"] if item["id"] == "delegated-tool-authority")
        accepted = cc.nested_text(fixture_model, configured["field"])
        body = (self.root / "instructions" / configured["file"]).read_text().rstrip("\n")
        record = {
            "instruction_id": configured["id"], "field": configured["field"],
            "model_id": fixture_model["slug"], "source_fingerprint": cc.source_fingerprint(self.source),
            "accepted_anchor": accepted, "anchor_sha256": cc.source_fingerprint(accepted.encode()),
            "replacement": body,
        }
        (self.root / "config/rebased-anchors.yaml").write_bytes(cc.canonical_json({"schema_version": 1, "records": [record]}))

    def model_row(self, model_id, messages):
        model = copy.deepcopy(json.loads(self.source)["models"][0])
        model["slug"] = model_id
        model["model_messages"] = messages
        return model

    def candidate_contents(self, note):
        contents = dict(zip(cc.FILES, cc.build(self.root, self.source)))
        report = json.loads(contents["catalog.applicability.json"])
        report["generation_note"] = note
        contents["catalog.applicability.json"] = cc.canonical_json(report)
        return contents

    def tearDown(self):
        self.temp.cleanup()

    def test_build_applies_all_exact_anchors_and_preserves_unrelated_data(self):
        source, base, improved, report = cc.build(self.root, self.source)
        self.assertEqual(source, self.source)
        self.assertEqual(json.loads(base), json.loads(self.source))
        output = json.loads(improved)["models"][0]
        self.assertEqual(output["extra"], {"keep": [1, 2]})
        self.assertEqual(output["model_messages"]["persistent_instructions"].count("Send a final answer"), 1)
        self.assertEqual(output["model_messages"]["persistent_instructions"].count("Use a registered async question"), 1)
        self.assertIn("Share meaningful progress", output["model_messages"]["instructions_template"])
        self.assertIn("Run independent operations concurrently", output["model_messages"]["instructions_template"])
        self.assertIn("Delegate when authorized", output["model_messages"]["multi_agent"]["role"]["root"])
        rows = json.loads(report)["instructions"]
        self.assertEqual([row["id"] for row in rows], [x["id"] for x in cc.config_data(self.root)["instructions"]])
        self.assertTrue(all(row["applied_model_ids"] == ["fixture.model"] for row in rows))

    def test_generation_is_content_addressed_and_sync_is_noop(self):
        first = cc.compile_and_commit(self.root, self.source)
        generation_set = set((self.root / cc.GENERATIONS).iterdir())
        target = os.readlink(str(self.root / cc.POINTER))
        second = cc.sync(self.root, False)
        self.assertEqual(first["status"], "updated")
        self.assertEqual(second["status"], "unchanged")
        self.assertEqual(os.readlink(str(self.root / cc.POINTER)), target)
        self.assertEqual(set((self.root / cc.GENERATIONS).iterdir()), generation_set)

    def test_current_generation_validates_report_and_four_file_address(self):
        cc.compile_and_commit(self.root, self.source)
        generation = cc.resolved_generation(self.root)
        report_path = generation / "catalog.applicability.json"
        original_report = report_path.read_bytes()
        report = json.loads(original_report)
        report["source_fingerprint"] = "0" * 64
        report_path.write_bytes(cc.canonical_json(report))
        with self.assertRaisesRegex(cc.CatalogError, "applicability"):
            cc.resolved_generation(self.root)
        report_path.write_bytes(original_report)
        with self.assertRaisesRegex(cc.CatalogError, "generation ID"):
            cc.validate_generation(generation, "0" * 64)
        report_path.write_bytes(original_report)
        improved_path = generation / "catalog.improved.json"
        improved_path.write_bytes(improved_path.read_bytes() + b" ")
        with self.assertRaisesRegex(cc.CatalogError, "generation ID"):
            cc.resolved_generation(self.root)

    def test_pointer_replace_failure_keeps_pointer_and_hint_aligned(self):
        cc.compile_and_commit(self.root, self.source)
        pointer = self.root / cc.POINTER
        hint = self.root / cc.POINTER_HINT
        old_pointer = os.readlink(str(pointer))
        old_hint = hint.read_bytes()
        contents = self.candidate_contents("new candidate")
        replace = os.replace

        def fail_pointer_replace(source, destination):
            if Path(destination) == pointer:
                raise OSError("injected pointer replacement failure")
            replace(source, destination)

        with patch.object(cc.os, "replace", side_effect=fail_pointer_replace):
            with self.assertRaisesRegex(cc.CatalogError, "cannot replace catalog.current"):
                cc.commit_generation(self.root, contents)
        self.assertEqual(os.readlink(str(pointer)), old_pointer)
        self.assertEqual(hint.read_bytes(), old_hint)

    def test_pointer_replace_failure_reconciles_old_hint_before_commit(self):
        cc.compile_and_commit(self.root, self.source)
        pointer = self.root / cc.POINTER
        hint = self.root / cc.POINTER_HINT
        old_pointer = os.readlink(str(pointer))
        hint.write_text("stale hint\n")
        contents = self.candidate_contents("new candidate")
        replace = os.replace

        def fail_pointer_replace(source, destination):
            if Path(destination) == pointer:
                raise OSError("injected pointer replacement failure")
            replace(source, destination)

        with patch.object(cc.os, "replace", side_effect=fail_pointer_replace):
            with self.assertRaisesRegex(cc.CatalogError, "cannot replace catalog.current"):
                cc.commit_generation(self.root, contents)
        self.assertEqual(os.readlink(str(pointer)), old_pointer)
        self.assertEqual(hint.read_text(), old_pointer + "\n")

    def test_pointer_hint_rereads_after_a_newer_pointer_supersedes_it(self):
        cc.compile_and_commit(self.root, self.source)
        original_contents = dict(zip(cc.FILES, cc.build(self.root, self.source)))
        newer_contents = self.candidate_contents("newer pointer")
        newer = cc.commit_generation(self.root, newer_contents)["pointer"]
        cc.commit_generation(self.root, original_contents)
        pointer = self.root / cc.POINTER
        hint = self.root / cc.POINTER_HINT
        older = os.readlink(str(pointer))
        hint.write_text(newer + "\n")
        write_hint = cc.atomic_write
        superseded = False

        def advance_pointer_after_hint_write(path, data):
            nonlocal superseded
            write_hint(path, data)
            if path == hint and data == (older + "\n").encode() and not superseded:
                temporary = self.root / ".race-pointer"
                os.symlink(newer, str(temporary))
                os.replace(str(temporary), str(pointer))
                superseded = True

        with patch.object(cc, "atomic_write", side_effect=advance_pointer_after_hint_write):
            stable_target = cc._sync_pointer_hint(self.root)
        self.assertTrue(superseded)
        self.assertEqual(stable_target, os.readlink(str(pointer)))
        self.assertEqual(hint.read_text(), stable_target + "\n")

    def test_noop_commit_reconciles_hint_after_indeterminate_post_replace_flush(self):
        cc.compile_and_commit(self.root, self.source)
        contents = self.candidate_contents("flush recovery candidate")
        pointer = self.root / cc.POINTER
        replace = os.replace
        flush = cc.fsync_dir
        pointer_replaced = False
        failed_flush = False

        def mark_pointer_replace(source, destination):
            nonlocal pointer_replaced
            replace(source, destination)
            if Path(destination) == pointer:
                pointer_replaced = True

        def fail_post_replace_flush(path):
            nonlocal failed_flush
            if pointer_replaced and Path(path) == self.root and not failed_flush:
                failed_flush = True
                raise OSError("injected post-replace flush failure")
            flush(path)

        with patch.object(cc.os, "replace", side_effect=mark_pointer_replace), patch.object(cc, "fsync_dir", side_effect=fail_post_replace_flush):
            with self.assertRaisesRegex(cc.CatalogError, "indeterminate commit after pointer replacement"):
                cc.commit_generation(self.root, contents)
        self.assertTrue(failed_flush)
        current_target = os.readlink(str(pointer))
        self.assertEqual((self.root / cc.POINTER_HINT).read_text(), current_target + "\n")
        result = cc.commit_generation(self.root, contents)
        self.assertEqual(result["status"], "unchanged")
        self.assertEqual(result["pointer"], os.readlink(str(pointer)))

    def test_pointer_restoration_directory_flush_failure_is_indeterminate(self):
        cc.compile_and_commit(self.root, self.source)
        pointer = self.root / cc.POINTER
        pointer.unlink()
        with patch.object(cc, "fsync_dir", side_effect=OSError("injected directory flush failure")):
            with self.assertRaisesRegex(cc.CatalogError, "indeterminate pointer restoration"):
                cc.resolved_generation(self.root)
        self.assertTrue(pointer.is_symlink())
        self.assertEqual(cc.resolved_generation(self.root).name, os.readlink(str(pointer)).split("/")[-1])

    def test_imported_model_rows_require_supported_codex_shape(self):
        catalog = json.loads(self.source)
        model = catalog["models"][0]
        self.assertIn("model_messages", model)
        self.assertIsInstance(model["supported_reasoning_levels"], list)
        cc.catalog_models(catalog)
        incomplete = copy.deepcopy(catalog)
        del incomplete["models"][0]["display_name"]
        with self.assertRaisesRegex(cc.CatalogError, "display_name"):
            cc.catalog_models(incomplete)
        wrong_type = copy.deepcopy(catalog)
        wrong_type["models"][0]["supported_reasoning_levels"] = "low"
        with self.assertRaisesRegex(cc.CatalogError, "supported_reasoning_levels"):
            cc.catalog_models(wrong_type)
        optional_variation = copy.deepcopy(catalog)
        optional_variation["models"][0]["model_specialty"] = "specialty"
        cc.catalog_models(optional_variation)
        optional_variation["models"][0].pop("model_specialty")
        optional_variation["models"][0]["preserved_extra"] = {"x": 1}
        cc.catalog_models(optional_variation)
        self.assertEqual(optional_variation["models"][0]["preserved_extra"], {"x": 1})

    def test_missing_installed_pointer_is_restored_from_relative_hint(self):
        cc.compile_and_commit(self.root, self.source)
        hint = self.root / cc.POINTER_HINT
        self.assertEqual(hint.read_text().strip(), os.readlink(str(self.root / cc.POINTER)))
        (self.root / cc.POINTER).unlink()
        relocated = self.root.with_name("relocated-package")
        self.root.rename(relocated)
        resolved = cc.resolved_generation(relocated)
        self.assertEqual(resolved.name, (relocated / cc.POINTER_HINT).read_text().strip().split("/")[-1])
        self.assertTrue((relocated / cc.POINTER).is_symlink())
        self.assertFalse(os.path.isabs(os.readlink(str(relocated / cc.POINTER))))

    def test_invalid_installed_pointer_hint_is_rejected(self):
        cc.compile_and_commit(self.root, self.source)
        (self.root / cc.POINTER).unlink()
        (self.root / cc.POINTER_HINT).write_text("../outside\n")
        with self.assertRaisesRegex(cc.CatalogError, "resolve inside"):
            cc.resolved_generation(self.root)
        self.assertFalse((self.root / cc.POINTER).exists())

    def test_post_install_restores_pointer_from_outside_package_cwd(self):
        package = Path(self.temp.name) / "installed-package"
        for directory in ("bin", "src", "config"):
            (package / directory).mkdir(parents=True, exist_ok=True)
        shutil.copy2(PROJECT / "bin/catalog-control", package / "bin/catalog-control")
        shutil.copy2(PROJECT / "bin/post-install", package / "bin/post-install")
        shutil.copy2(PROJECT / "src/catalog_control.py", package / "src/catalog_control.py")
        shutil.copytree(PROJECT / "instructions", package / "instructions")
        shutil.copytree(PROJECT / "config", package / "config", dirs_exist_ok=True)
        generation = cc.resolved_generation(PROJECT)
        shutil.copytree(generation, package / cc.GENERATIONS / generation.name)
        shutil.copy2(PROJECT / cc.POINTER_HINT, package / cc.POINTER_HINT)
        result = subprocess.run([str(package / "bin/post-install")], cwd=self.temp.name, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        pointer = package / cc.POINTER
        self.assertTrue(pointer.is_symlink())
        self.assertFalse(os.path.isabs(os.readlink(str(pointer))))
        self.assertEqual(cc.resolved_generation(package).name, generation.name)

    def test_instruction_body_must_be_markdown_inside_instruction_directory(self):
        cfg_path = self.root / "config/catalog.yaml"
        cfg = cc.config_data(self.root)
        cfg["instructions"][0]["file"] = "../outside.md"
        (self.root / "outside.md").write_text("outside")
        cfg_path.write_bytes(cc.canonical_json(cfg))
        with self.assertRaisesRegex(cc.CatalogError, "instruction path"):
            cc.config_data(self.root)
        cfg["instructions"][0]["file"] = "escape.md"
        (self.root / "instructions/escape.md").symlink_to(self.root / "outside.md")
        cfg_path.write_bytes(cc.canonical_json(cfg))
        with self.assertRaisesRegex(cc.CatalogError, "instruction path"):
            cc.config_data(self.root)
        cfg["instructions"][0]["file"] = "completion-outcome.txt"
        cfg_path.write_bytes(cc.canonical_json(cfg))
        with self.assertRaisesRegex(cc.CatalogError, "instruction path"):
            cc.config_data(self.root)

    def test_stale_rebase_conflicts_even_when_original_anchor_reappears(self):
        cfg = cc.config_data(self.root)
        for item in cfg["instructions"]:
            if item["id"] != "completion-outcome":
                item["enabled"] = False
        (self.root / "config/catalog.yaml").write_bytes(cc.canonical_json(cfg))
        accepted = "A previously reviewed but now stale paragraph."
        replacement = (self.root / "instructions/completion-outcome.md").read_text().rstrip("\n")
        record = {
            "instruction_id": "completion-outcome",
            "field": "model_messages.persistent_instructions",
            "model_id": "fixture.model",
            "source_fingerprint": "0" * 64,
            "accepted_anchor": accepted,
            "anchor_sha256": cc.source_fingerprint(accepted.encode("utf-8")),
            "replacement": replacement,
        }
        (self.root / "config/rebased-anchors.yaml").write_bytes(cc.canonical_json({"schema_version": 1, "records": [record]}))
        with self.assertRaises(cc.CatalogError) as raised:
            cc.build(self.root, self.source)
        self.assertIn("fingerprint", raised.exception.details["conflicts"][0]["reason"])

    def test_stale_rebase_with_missing_target_field_is_a_conflict(self):
        cfg = cc.config_data(self.root)
        for item in cfg["instructions"]:
            item["enabled"] = item["id"] == "completion-outcome"
        (self.root / "config/catalog.yaml").write_bytes(cc.canonical_json(cfg))
        catalog = json.loads(self.source)
        catalog["models"][0]["model_messages"].pop("persistent_instructions")
        source = cc.canonical_json(catalog)
        instruction = next(item for item in cfg["instructions"] if item["id"] == "completion-outcome")
        accepted = "an accepted earlier anchor"
        body = (self.root / "instructions" / instruction["file"]).read_text().rstrip("\n")
        record = {
            "instruction_id": instruction["id"], "field": instruction["field"],
            "model_id": catalog["models"][0]["slug"], "source_fingerprint": "0" * 64,
            "accepted_anchor": accepted, "anchor_sha256": cc.source_fingerprint(accepted.encode()),
            "replacement": body,
        }
        (self.root / "config/rebased-anchors.yaml").write_bytes(cc.canonical_json({"schema_version": 1, "records": [record]}))
        with self.assertRaises(cc.CatalogError) as raised:
            cc.build(self.root, source)
        conflict = raised.exception.details["conflicts"][0]
        self.assertEqual(conflict["instruction_id"], instruction["id"])
        self.assertIn("fingerprint", conflict["reason"])

    def test_unknown_set_version_leaves_authored_config_unchanged(self):
        cc.compile_and_commit(self.root, self.source)
        config_path = self.root / "config/catalog.yaml"
        original = config_path.read_bytes()
        with self.assertRaisesRegex(cc.CatalogError, "absent from source"):
            cc.edit_version(self.root, "unknown-model", "v2")
        self.assertEqual(config_path.read_bytes(), original)

    def test_instruction_paths_reject_internal_symlink_and_non_markdown(self):
        cfg_path = self.root / "config/catalog.yaml"
        cfg = cc.config_data(self.root)
        (self.root / "instructions/alias.md").symlink_to(self.root / "instructions/completion-outcome.md")
        cfg["instructions"][0]["file"] = "alias.md"
        cfg_path.write_bytes(cc.canonical_json(cfg))
        with self.assertRaisesRegex(cc.CatalogError, "instruction path"):
            cc.config_data(self.root)

    def test_drift_conflict_keeps_previous_pointer(self):
        cc.compile_and_commit(self.root, self.source)
        pointer_before = os.readlink(str(self.root / cc.POINTER))
        drifted = self.source.replace(b"Only send a `final` message", b"No longer this anchor", 1)
        with self.assertRaises(cc.CatalogError) as raised:
            cc.compile_and_commit(self.root, drifted)
        self.assertEqual(raised.exception.details["conflicts"][0]["instruction_id"], "completion-outcome")
        self.assertEqual(os.readlink(str(self.root / cc.POINTER)), pointer_before)

    def test_scoped_rebase_record_applies_only_to_exact_model_and_field(self):
        cfg = cc.config_data(self.root)
        instruction = next(item for item in cfg["instructions"] if item["id"] == "completion-outcome")
        instruction["anchor"] = "intentionally absent legacy anchor"
        (self.root / "config/catalog.yaml").write_bytes(cc.canonical_json(cfg))
        current = "prefix\nOnly send a `final` message after concluding that no follow-up or proactive work could be a useful continuation of any user request in the current turn.\nsuffix"
        fixture = {"models": [self.model_row("fixture.model", {"persistent_instructions": current, "instructions_template": "", "multi_agent": {"role": {"root": ""}}})]}
        source = cc.canonical_json(fixture)
        # Disable the other four proposal records for this focused rebase test.
        cfg = cc.config_data(self.root)
        for item in cfg["instructions"]:
            if item["id"] != "completion-outcome":
                item["enabled"] = False
        (self.root / "config/catalog.yaml").write_bytes(cc.canonical_json(cfg))
        body = (self.root / "instructions/completion-outcome.md").read_text().rstrip("\n")
        accepted = "Only send a `final` message after concluding that no follow-up or proactive work could be a useful continuation of any user request in the current turn."
        record = {"instruction_id": "completion-outcome", "field": "model_messages.persistent_instructions", "model_id": "fixture.model", "source_fingerprint": cc.source_fingerprint(source), "accepted_anchor": accepted, "anchor_sha256": cc.source_fingerprint(accepted.encode()), "replacement": body}
        (self.root / "config/rebased-anchors.yaml").write_bytes(cc.canonical_json({"schema_version": 1, "records": [record]}))
        improved = json.loads(cc.build(self.root, source)[2])["models"][0]
        self.assertIn(body, improved["model_messages"]["persistent_instructions"])
        self.assertIn("prefix\n", improved["model_messages"]["persistent_instructions"])

    def test_scoped_exclusions_skip_only_named_models_and_other_rebases_apply(self):
        cfg = cc.config_data(self.root)
        by_instruction = {item["id"]: item for item in cfg["instructions"]}
        anchors = {key: item["anchor"] for key, item in by_instruction.items()}
        accepted = "A unique current paragraph about concurrent independent tasks."
        models = []
        for model_id in ("gpt-6.3-astra", "gpt-5.5"):
            models.append(self.model_row(model_id, {
                "persistent_instructions": anchors["completion-outcome"] + "\n" + anchors["async-message-fallback"],
                "instructions_template": anchors["progress-wait-monitoring"] + "\nA model-specific parallelism paragraph.",
                "multi_agent": {"role": {"root": anchors["delegated-tool-authority"]}},
            }))
        models.append(self.model_row("fixture.model", {
            "persistent_instructions": anchors["completion-outcome"] + "\n" + anchors["async-message-fallback"],
            "instructions_template": anchors["progress-wait-monitoring"] + "\n" + accepted,
            "multi_agent": {"role": {"root": anchors["delegated-tool-authority"]}},
        }))
        source = cc.canonical_json({"models": models})
        parallel = by_instruction["parallelism-concise"]
        body = (self.root / "instructions" / parallel["file"]).read_text().rstrip("\n")
        record = {
            "instruction_id": "parallelism-concise",
            "field": parallel["field"],
            "model_id": "fixture.model",
            "source_fingerprint": cc.source_fingerprint(source),
            "accepted_anchor": accepted,
            "anchor_sha256": cc.source_fingerprint(accepted.encode("utf-8")),
            "replacement": body,
        }
        exclusions = [
            {"instruction_id": "parallelism-concise", "field": parallel["field"], "model_id": "gpt-6.3-astra", "source_fingerprint": cc.source_fingerprint(source), "reason": "No unique parallelism target exists in this model's instructions_template."},
            {"instruction_id": "parallelism-concise", "field": parallel["field"], "model_id": "gpt-5.5", "source_fingerprint": cc.source_fingerprint(source), "reason": "The current text requires multi_tool_use.parallel, while the pinned body specifies functions.exec and Promise.allSettled."},
        ]
        (self.root / "config/rebased-anchors.yaml").write_bytes(cc.canonical_json({"schema_version": 1, "records": [record], "exclusions": exclusions}))
        _, _, improved_bytes, report_bytes = cc.build(self.root, source)
        improved_models = {m["slug"]: m for m in json.loads(improved_bytes)["models"]}
        report = {row["id"]: row for row in json.loads(report_bytes)["instructions"]}
        self.assertIn(body, improved_models["fixture.model"]["model_messages"]["instructions_template"])
        self.assertIn("A model-specific parallelism paragraph.", improved_models["gpt-6.3-astra"]["model_messages"]["instructions_template"])
        self.assertIn("A model-specific parallelism paragraph.", improved_models["gpt-5.5"]["model_messages"]["instructions_template"])
        self.assertEqual(report["parallelism-concise"]["applied_model_ids"], ["fixture.model"])
        skipped = {item["model_id"]: item["reason"] for item in report["parallelism-concise"]["skipped"]}
        self.assertEqual(set(skipped), {"gpt-6.3-astra", "gpt-5.5"})
        self.assertIn("No unique parallelism target", skipped["gpt-6.3-astra"])
        self.assertIn("multi_tool_use.parallel", skipped["gpt-5.5"])
        self.assertTrue(all(report[ident]["applied_model_ids"] == [m["slug"] for m in models] for ident in (
            "completion-outcome", "progress-wait-monitoring", "delegated-tool-authority", "async-message-fallback"
        )))

        exclusions[0]["model_id"] = "unknown.model"
        (self.root / "config/rebased-anchors.yaml").write_bytes(cc.canonical_json({"schema_version": 1, "records": [record], "exclusions": exclusions}))
        with self.assertRaisesRegex(cc.CatalogError, "absent from source"):
            cc.build(self.root, source)

    def test_import_uses_bundled_cli_and_preserves_authored_files(self):
        fake = Path(self.temp.name) / "fake-codex"
        fake.write_text("#!/bin/sh\ncat '" + str(FIXTURE) + "'\n")
        fake.chmod(0o755)
        original_config = (self.root / "config/catalog.yaml").read_bytes()
        original_instruction = (self.root / "instructions/completion-outcome.md").read_bytes()
        env_value = os.environ.get("CATALOG_CONTROL_CODEX")
        os.environ["CATALOG_CONTROL_CODEX"] = str(fake)
        try:
            result = cc.sync(self.root, True)
        finally:
            if env_value is None:
                os.environ.pop("CATALOG_CONTROL_CODEX", None)
            else:
                os.environ["CATALOG_CONTROL_CODEX"] = env_value
        self.assertEqual(result["status"], "updated")
        self.assertEqual((self.root / "config/catalog.yaml").read_bytes(), original_config)
        self.assertEqual((self.root / "instructions/completion-outcome.md").read_bytes(), original_instruction)

    def test_prompt_export_maps_model_fields_deduplicates_and_is_idempotent(self):
        catalog = json.loads(self.source)
        catalog["models"][0]["model_messages"]["extra_prompt_list"] = ["array prompt", None, 17]
        duplicate = copy.deepcopy(catalog["models"][0])
        duplicate["slug"] = "fixture.model.copy"
        catalog["models"].append(duplicate)
        source = cc.canonical_json(catalog)
        rebase = json.loads((self.root / "config/rebased-anchors.yaml").read_text())
        records = list(rebase["records"])
        duplicate_records = []
        for record in records:
            record["source_fingerprint"] = cc.source_fingerprint(source)
            copied = dict(record)
            copied["model_id"] = duplicate["slug"]
            duplicate_records.append(copied)
        rebase["records"] = records + duplicate_records
        (self.root / "config/rebased-anchors.yaml").write_bytes(cc.canonical_json(rebase))
        generation_id = cc.compile_and_commit(self.root, source)["generation"]

        command = [
            sys.executable, str(PROJECT / "bin/catalog-control"), "--root", str(self.root),
            "export-prompts", "--generation", generation_id, "--date", "2027-01-01",
        ]
        first = subprocess.run(command, capture_output=True, text=True, check=False)
        second = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(json.loads(first.stdout)["base"]["status"], "updated")
        self.assertEqual(json.loads(first.stdout)["improved"]["status"], "updated")
        self.assertEqual(json.loads(second.stdout)["base"]["status"], "unchanged")
        self.assertEqual(json.loads(second.stdout)["improved"]["status"], "unchanged")

        base_history = [json.loads(line) for line in (self.root / "prompt-history/base.jsonl").read_text().splitlines()]
        self.assertEqual(len(base_history), 1)
        keys = base_history[0]["entries"]
        self.assertIn("base/fixture.model/base_instructions", keys)
        self.assertIn("base/fixture.model.copy/base_instructions", keys)
        self.assertIn("base/fixture.model/model_messages/extra_prompt_list/0", keys)
        self.assertNotIn("base/fixture.model/model_messages/extra_prompt_list/1", keys)
        self.assertLess(len(set(keys.values())), len(keys))
        for digest in set(keys.values()):
            self.assertTrue((self.root / "prompt-history/objects" / (digest + ".md")).is_file())

    def test_prompt_diff_reports_model_field_changes(self):
        generation_id = cc.compile_and_commit(self.root, self.source)["generation"]
        result = subprocess.run(
            [sys.executable, str(PROJECT / "bin/catalog-control"), "--root", str(self.root), "prompt-diff", "--generation", generation_id],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertIn("changed", report)
        self.assertTrue(any("fixture.model" in row["entry"] for row in report["changed"]))

    def test_prompt_history_advances_base_and_improved_independently(self):
        first_generation = cc.compile_and_commit(self.root, self.source)["generation"]
        first = cc.export_prompts(self.root, "2027-01-01", first_generation)
        self.assertEqual(first["base"]["status"], "updated")
        self.assertEqual(first["improved"]["status"], "updated")

        instruction = next(
            item for item in cc.config_data(self.root)["instructions"]
            if item["id"] == "delegated-tool-authority"
        )
        body_path = self.root / "instructions" / instruction["file"]
        new_body = body_path.read_text(encoding="utf-8").rstrip("\n") + "\nKeep this check evidence-backed."
        body_path.write_text(new_body, encoding="utf-8")
        rebase = json.loads((self.root / "config/rebased-anchors.yaml").read_text())
        rebase["records"][0]["replacement"] = new_body
        (self.root / "config/rebased-anchors.yaml").write_bytes(cc.canonical_json(rebase))
        second_generation = cc.compile_and_commit(self.root, self.source)["generation"]
        second = cc.export_prompts(self.root, "2027-01-02", second_generation)

        self.assertEqual(second["base"]["status"], "unchanged")
        self.assertEqual(second["improved"]["status"], "updated")
        self.assertEqual(len((self.root / "prompt-history/base.jsonl").read_text().splitlines()), 1)
        self.assertEqual(len((self.root / "prompt-history/improved.jsonl").read_text().splitlines()), 2)

    def test_concurrent_prompt_exports_append_only_one_history_row(self):
        cc.compile_and_commit(self.root, self.source)
        command = [
            sys.executable, str(PROJECT / "bin/catalog-control"), "--root", str(self.root),
            "export-prompts", "--date", "2027-01-01",
        ]
        processes = [subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(2)]
        results = [process.communicate() + (process.returncode,) for process in processes]
        self.assertTrue(all(returncode == 0 for _, _, returncode in results), results)
        statuses = [json.loads(stdout)["base"]["status"] for stdout, _, _ in results]
        self.assertCountEqual(statuses, ["updated", "unchanged"])
        for variant in ("base", "improved"):
            rows = (self.root / "prompt-history" / (variant + ".jsonl")).read_text().splitlines()
            self.assertEqual(len(rows), 1)


if __name__ == "__main__":
    unittest.main()
