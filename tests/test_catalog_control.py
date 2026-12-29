import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from src import catalog_control as cc


PROJECT = Path(__file__).resolve().parents[1]
FIXTURE = PROJECT / "tests/fixtures/synthetic-catalog.json"


class CatalogControlTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "project"
        shutil.copytree(PROJECT / "config", self.root / "config")
        shutil.copytree(PROJECT / "instructions", self.root / "instructions")
        (self.root / "config/rebased-anchors.yaml").write_bytes(b'{"schema_version":1,"records":[]}\n')
        (self.root / "src").mkdir()
        self.source = FIXTURE.read_bytes()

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
        fixture = {"models": [{"slug": "fixture.model", "model_messages": {"persistent_instructions": current, "instructions_template": "", "multi_agent": {"role": {"root": ""}}}}]}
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
            models.append({"slug": model_id, "model_messages": {
                "persistent_instructions": anchors["completion-outcome"] + "\n" + anchors["async-message-fallback"],
                "instructions_template": anchors["progress-wait-monitoring"] + "\nA model-specific parallelism paragraph.",
                "multi_agent": {"role": {"root": anchors["delegated-tool-authority"]}},
            }})
        models.append({"slug": "fixture.model", "model_messages": {
            "persistent_instructions": anchors["completion-outcome"] + "\n" + anchors["async-message-fallback"],
            "instructions_template": anchors["progress-wait-monitoring"] + "\n" + accepted,
            "multi_agent": {"role": {"root": anchors["delegated-tool-authority"]}},
        }})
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
