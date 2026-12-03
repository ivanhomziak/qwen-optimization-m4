# Qwen optimization — MacBook Air M4, 32 GB

Reproducible local coding setup using Docker Desktop Model Runner, native llama.cpp/Metal and Qwen Code. The default profile uses **32K context, Q4_K_M weights and one inference slot**. A 40K option is available. Models run sequentially.

| Role | Model | Context by default | Artifact publisher |
| --- | --- | --- | --- |
| PLAN / REVIEW | Qwen3.8-27B | 32,768 | Docker Verified Publisher |
| IMPLEMENT | Qwen3.6-35B-A3B | 32,768 | Docker Verified Publisher |

Alibaba publishes the original models in the [Qwen organization](https://huggingface.co/Qwen). This setup downloads quantized GGUF packages published by **Docker**. Their origin, exact OCI manifest digests and the pinned Qwen Code release are recorded in [config/sources.lock.json](config/sources.lock.json). The quantized packages are a separate distribution from Alibaba's original weights. A verified publisher or a matching digest does not certify that a model or runtime is vulnerability-free.

## Install on another Mac

Prerequisites:

- Apple Silicon macOS with at least 32 GiB unified memory and Python 3.9+.
- Current [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed and running. Enable Model Runner and host TCP access on loopback port `12434` in Docker Desktop settings.
- Docker context `desktop-linux`. Run as a regular user. Close other coding agents and inference clients during setup.
- Internet access for the initial official Qwen Code release and Docker model downloads. Allow tens of gigabytes of free disk space for the two Q4 models.

```bash
git clone https://github.com/ivanhomziak/qwen-optimization-m4.git
cd qwen-optimization-m4
bash bootstrap.sh
```

This runs offline tests, installs the pinned Qwen Code standalone archive with its bundled Node.js, downloads both models by digest, verifies their identities, configures 32K/one slot, runs short synthetic inference tests and saves Qwen Code profiles. Each tested model is unloaded afterwards. Installation does not require Homebrew or a separate Node.js installation. Docker Desktop is a manual prerequisite.

The managed Qwen Code installation lives under `~/.local/share/qwen-optimization-m4/qwen-code-0.29.3/`. Use `workflow.py` below or the absolute executable path printed by setup. Existing global `qwen` executables and shell startup files are preserved. Qwen Code is now the default agent. Optional existing Junie installations can still receive profiles with `--agent both` or `--agent junie`.

For an existing checkout, close agent sessions and run:

```bash
git pull --ff-only
bash bootstrap.sh
```

Repeated setup reuses matching artifacts and configuration. It checks model identity again. To repeat inference even when settings already match, add `--verify`.

```bash
# 40K on both models; validate memory pressure on the actual laptop
bash bootstrap.sh --context 40960

# Install only the engineer for a single-model baseline
bash bootstrap.sh --model qwen36

# Read-only operational diagnostics for the default two-model profile
python3 setup.py --check

# Offline tests without Docker, downloads or user-settings writes
python3 setup.py --self-test
python3 -m unittest discover -s tests -v
```

Use the same `--context`, `--model`, `--agent` and `--q8-cache` choices with `--check` as with installation. A fresh machine will fail `--check` until installation completes. `--check` does not load a model or prove full-context stability.

## PLAN → IMPLEMENT → REVIEW

Run these from this setup checkout, pointing `--project` at the repository you want to work on. Configure **both models with the same context** for this launcher. Finish and exit each interactive session before starting the next one.

```bash
python3 workflow.py plan --project /absolute/path/to/project \
  --task "Plan asynchronous payment processing. Inspect existing code and prepare spec, plan, contracts and tasks for my approval."

python3 workflow.py implement --project /absolute/path/to/project \
  --task "I approve specs/001-payments/plan.md. Implement T001 from specs/001-payments/tasks.md and run its acceptance checks."

python3 workflow.py review --project /absolute/path/to/project \
  --task "Review the current diff against specs/001-payments. Report defects and test evidence."
```

The implementation command is an example of **explicit plan approval**. Use it after reviewing your actual plan and replace the feature path/task ID.

`workflow.py` selects the local model/provider, checks both configured profiles and model identities, prevents a second launcher session with a local lock, unloads the previous selected model and unloads the active model on normal exit/error. It refuses to unload unrelated models. Other applications can bypass this launcher's lock, so keep IDE agents and other inference clients closed. After a forced termination, inspect `docker model ps` and unload any remaining model manually.

All roles use interactive confirmation for edits and shell commands. An existing stricter `plan` approval mode is preserved. The launcher disables extensions and rejects declared auto-approval rules, hooks, MCP servers, proxies, and conflicting project/system routing settings. Review those integrations separately before enabling them through a separately configured agent session. This check is not a complete audit of every possible runtime override.

The [role prompts](prompts/) define behavior and handoff expectations. They do **not** create filesystem access controls. The agent runs with your user's permissions. Use a dedicated checkout with no credentials, review requested commands and diffs, and use an independently configured sandbox/VM when stronger isolation is required. Running the inference engine through Docker does not isolate a host coding agent.

For a 40K installation, add `--context 40960` to each workflow command. For an experimental Q8 KV-cache installation, also add `--q8-cache`.

## Spec Kit and bounded context

Spec Kit provides commands, templates and artifacts. Model selection and lifecycle belong to this launcher. Spec Kit and Graphify are optional project tools, installed and reviewed separately from model setup.

With the current official Specify CLI already installed, add its Qwen integration in the target project:

```bash
cd /absolute/path/to/project
specify integration install qwen
```

For a new project, use `specify init my-project --integration qwen`. Read the [official integration instructions](https://github.github.com/spec-kit/integrations/qwen.html) for the installed version. These commands create project instructions; review them before use.

| Phase | Suggested Spec Kit commands | Handoff |
| --- | --- | --- |
| PLAN | `/speckit.specify`, `/speckit.clarify`, `/speckit.plan`, `/speckit.tasks`, `/speckit.analyze` | Approved spec, plan, contracts, task IDs and acceptance checks |
| IMPLEMENT | `/speckit.implement`, restricted in the prompt to the approved task | Diff, test results, completed task and remaining work |
| REVIEW | Review against artifacts; `/speckit.converge` when supported | Findings and acceptance-criteria coverage |

Establish `/speckit.constitution` once per project and use `/speckit.checklist` when useful. Availability depends on your installed Spec Kit version. A slash command does not switch models or enforce the architect's permissions.

A feature of roughly 1,000 lines should be split by behavior and dependencies. Keep a compact checkpoint with artifact paths, decisions, changed files, validation results and the next task. Load the current task plus relevant code. Avoid full repository dumps and full Maven logs. A second model has to demonstrate a quality benefit over the single-model baseline.

## Configuration and context budgets

| Setting | Default |
| --- | --- |
| Context per model | 32,768 tokens |
| Optional target | 40,960 tokens |
| Parallel inference slots | 1 per model |
| Qwen Code maximum output | 8,192 tokens per request |
| Automatic compaction target | 50% |
| Request / stream idle timeout | 600 seconds |
| Agent retries | 1 |
| Temperature / top-p | 0.6 / 0.95 |
| KV cache | Backend default; `--q8-cache` is experimental |
| Qwen Code automatic updates | Disabled to retain the selected release; update pins deliberately |

Input, instructions, tool results, history, reasoning and generated output compete for context. Compaction is lossy and the threshold is not a hard limit. Saving a checkpoint is still necessary. The default does not enable speculative decoding/MTP. A model or runtime supporting it does not mean this configuration uses it.

The prior 48K, 64K and 96K options remain explicit experiments. Start at 32K on the M4 Air and evaluate 40K with representative tasks. Watch Activity Monitor Memory Pressure, swap growth, time to first token, long-prompt latency, tool-call errors and test pass rates. Screenshots labelled “Estimated” are not measurements of this laptop.

```bash
python3 setup.py --apply --context 40960
python3 setup.py --check --context 40960

# Return both models to 32K
python3 setup.py --apply --context 32768

# Explicit experiment, not the default recommendation for 32 GB
python3 setup.py --apply --context 98304
```

Stored runtime checks compare context, backend and the full runtime flag list. Smoke tests check a fresh initialization with one slot and the requested context plus a short synthetic completion. They do not fill the context window or test the coding agent's complete tool loop. Log format changes or unavailable runtime readback can cause verification to fail.

Qwen settings are merged into `~/.qwen/settings.json`. The old Qwen3.8 `latest` provider entry is migrated to the explicit Q4 tag. Other provider entries and unrelated settings are preserved. Existing `tools.allowed` and `permissions.allow` auto-approval lists are cleared; deny rules remain. Existing stricter plan mode remains. Each changed JSON file receives a private backup and an atomic replacement. Concurrent file changes are rejected.

## Supply chain, privacy and limitations

- **Model identity:** downloads use immutable OCI digest references from the lock file. Before configuration/inference, default `docker model inspect` JSON must return the expected full manifest digest. A changed or unknown artifact stops setup. The OpenAI API's `owned_by` field is not publisher verification. Docker handles layer-integrity validation during download; this script does not independently rehash every cached model byte.
- **Agent installation:** a fixed official QwenLM GitHub release is downloaded over HTTPS. Size and SHA256 are verified before extraction. Archive traversal, symlinks, hardlinks, special files and duplicate paths are rejected. No downloaded installer shell script, pickle model or model-provided Python is executed. The agent executable is run only after successful archive verification and layout validation.
- **Trust boundary:** checksums establish artifact identity relative to this repository's lock file. They do not detect malicious learned behavior, prove the publisher's account was never compromised, or protect against an already compromised local account. GGUF/data files can still trigger bugs in their readers. Keep macOS, Docker Desktop and the inference runtime updated.
- **Tool access:** confirmation defaults reduce unattended actions. The selected model can suggest unsafe commands. Inspect each approval and the resulting diff. User/project/system settings, environment variables, MCP servers, extensions and skills need their own review. Prompt instructions are not a sandbox.
- **Network:** inference profiles point to `127.0.0.1:12434`. The Model Runner API has no authentication; keep it on loopback. `DMR_API_KEY=not-needed` is a client placeholder. Local routing alone does not enforce a network deny rule. Tools, dependencies and extensions can contact external services.
- **Privacy:** missing Qwen usage-statistics/telemetry/prompt-logging fields default to off on setup. Explicit existing values are preserved for review, including required organizational logging. Cross-session agent messaging defaults to off. Settings from other scopes may override these values. Docker Desktop analytics and optional Junie telemetry are separate.

```bash
python3 setup.py --security-check --agent qwen
```

This static report reads profiles without inference, network access or changes. Exit code `2` means that effective behavior still needs review. It does not certify zero egress or policy compliance. The legacy `--harden` flag remains accepted; confirmation defaults are now always part of apply/install.

For Junie, install the executable from [JetBrains](https://www.jetbrains.com/junie/) yourself first, then run `python3 setup.py --install --agent both`. This repository no longer runs a mutable Junie installer automatically. It generates `~/.junie/models/qwen36-local.json` and `qwen38-local.json` and sets `brave: false` in the default Junie home. Junie helper routing and telemetry require separate validation. The sequential workflow launcher uses Qwen Code.

## Updates, recovery and session continuity

Update the source lock only after checking the publisher's release/tag page, complete digest/checksum and release notes. Do not copy a checksum from the same untrusted download you are trying to validate. Run offline tests, then a short inference and a representative task on the Mac. Qwen Code auto-updates are disabled for reproducibility, so periodically review and update its pinned version for security fixes.

On an identity mismatch, inspect `docker model inspect MODEL` and the lock file before taking action. Setup deliberately stops rather than replacing an unexpected installed artifact. Removal/re-download is a separate explicit decision. Do not bypass the check by inventing a digest.

On a failed install or smoke test, model/runtime state may already have changed. JSON profile updates are atomic individually, not a transaction across all files. Re-run `--check` with your desired options, then `--apply` or `--install` after resolving the reported failure. Restore a named JSON backup when necessary. Failed archive staging is removed automatically.

For session continuation, use a compact checkpoint in the target repository or run the absolute Qwen executable printed by setup with the same local `--auth-type openai --model MODEL --approval-mode default` arguments and `--continue`/`--resume`. Use the same project and branch. Resuming restores saved conversation history, not an interrupted command or live KV cache. Review the current diff/test reports before repeating work. Direct CLI sessions bypass the workflow launcher's lock and additional preflight checks.

## Validation and sources

Offline checks cover profile migration/idempotence, 32K/40K settings, confirmation bypass removal, identity failures before side effects, digest-based pulls, archive checksum failures, safe extraction, managed installation reuse, launcher locking and role routing. They use mocks for downloads and Docker. Physical MacBook Air M4 installation, real GGUF tool calls, full-context memory usage and throughput remain to be measured.

- [Official Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)
- [Official Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)
- [Docker Qwen3.6 artifacts](https://hub.docker.com/r/ai/qwen3.6/tags) and [Qwen3.8 artifacts](https://hub.docker.com/r/ai/qwen3.8/tags)
- [Pinned Qwen Code release](https://github.com/QwenLM/qwen-code/releases/tag/v0.29.3)
- [Qwen Code settings](https://qwenlm.github.io/qwen-code-docs/en/users/configuration/settings/)
- [Docker Model Runner execution and isolation](https://docs.docker.com/ai/model-runner/)
- [Spec Kit](https://github.com/github/spec-kit) and [Qwen integration](https://github.github.com/spec-kit/integrations/qwen.html)
