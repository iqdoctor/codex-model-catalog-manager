import json
import copy
import os
import shutil
import subprocess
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
        generated = cc.build(self.root, self.source)
        contents = dict(zip(cc.FILES, generated))
        report = json.loads(contents["catalog.applicability.json"])
        report["generation_note"] = "new candidate"
        contents["catalog.applicability.json"] = cc.canonical_json(report)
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


if __name__ == "__main__":
    unittest.main()
