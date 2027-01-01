# Codex Model Catalog Manager

Standalone `catalog-control` plugin for inspecting and deterministically compiling Codex bundled model catalogs. Authored YAML and fixed-name instruction Markdown are inputs; JSON output is stored in content-addressed generations behind the relative `catalog.current` symlink.

## Requirements

- Python 3.9 or newer; the CLI uses only the Python standard library.
- Codex CLI only for `sync --import`.

`config/catalog.yaml` and `config/rebased-anchors.yaml` use the JSON-compatible subset of YAML 1.2. This keeps parsing dependency-free while the files remain valid YAML.

## Commands

```sh
bin/catalog-control instructions
bin/catalog-control sync --import  # import current `codex debug models --bundled` output
bin/catalog-control models
bin/catalog-control set-version gpt-example v2
bin/catalog-control sync           # deterministic rebuild; no exporter or LLM call
bin/catalog-control applicability
bin/catalog-control export-prompts --generation <generation-id> --date 2027-01-01
bin/catalog-control prompt-diff --generation <generation-id>
bin/catalog-control validate
python3 -m unittest discover -s tests
```

Plain `sync` requires an existing `catalog.current`; the first generation must be created with `sync --import`. Import and sync validate all candidates before replacing the pointer. A failed patch or build leaves the current generation active. Each generation contains `catalog.source.json`, `catalog.base.json`, `catalog.improved.json`, and `catalog.applicability.json`; the source snapshot is the exact exporter stdout bytes.

Instruction drift is handled through the skill's reviewed, exact-model rebase flow. The CLI never calls an LLM. Rebase records retain their model/field scope and bind to the exact source fingerprint.

`export-prompts` extracts `base_instructions` and each string-valued leaf under `model_messages` from the selected generation (or `catalog.current`). It writes one content-addressed Markdown object per unique body under `prompt-history/objects/` and independent `base.jsonl` / `improved.jsonl` manifests. Each entry is keyed by variant, model ID, and JSON Pointer. Missing, null, and non-string values are omitted. A history row is appended only when that variant's extracted mapping changes; the optional date makes snapshots reproducible. `prompt-diff` emits machine-readable added, removed, changed, and unchanged entries between base and improved.

## Runtime limits

The configured improved catalog is a full catalog replacement. Bundled catalog presence does not establish account availability. Per-model V1/V2 metadata is experimental and depends on exact Codex version and thread state. With the global `features.multi_agent_v2` feature left unset, selected-model catalog metadata can apply on the documented build; a globally enabled V2 feature overrides it. Existing threads may retain a pinned runtime, so a new thread may be needed. This package does not edit `~/.codex/config.toml` or delete local files.

## Plugin layout

The root `plugin.json`, `.claude-plugin/plugin.json`, `.zcode-plugin/plugin.json`, and `skills/catalog-control/SKILL.md` provide entry points for Codex CLI, Claude Code, GJC, and ZCode. After `codex plugin add`, run `bin/post-install` from the installed plugin directory. This required step validates the retained generation and creates the relative `catalog.current` pointer if the installer omitted it. V1 contains no lifecycle hooks. Private local state is ignored by `.gitignore`, while catalog generations and pointer files are committed; import a catalog before using generated-catalog commands.
