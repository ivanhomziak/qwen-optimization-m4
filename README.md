# Qwen optimization — MacBook Air M4

Install and configure local Qwen3.6 and Qwen3.8 coding-agent profiles on Apple Silicon with Docker Desktop Model Runner (native llama.cpp/Metal), standalone Junie CLI and standalone Qwen Code CLI (also usable with compatible IDE integrations).

**Both models default to 96K (98,304 tokens).** This is an experimental profile on 32 GiB unified memory, especially for dense Qwen3.8. The models are alternatives, not concurrent inference workers. A short inference does not prove full-context stability. Use only in environments authorized for local AI processing.

## Fresh-machine MTP bootstrap

```bash
bash bootstrap.sh --model both --allow-community-model
```

This is the MTP-specific entry point. It checks/reuses prerequisites, starts and enables Docker Model Runner when needed, installs missing agents, provisions missing models, configures 96K and verifies inference. See the MTP section for the required approval of the pinned community Qwen3.8 GGUF. Use only in an authorized environment. If GitHub DNS is unavailable, obtain the checkout through an approved network or approved offline transfer; the script cannot fetch code it has not received.

## Prerequisites

- Apple Silicon macOS, 32 GiB or more for 96K, Python 3.9+.
- Docker Desktop already installed and running, with Model Runner and authorized host TCP access on loopback port 12434 enabled.
- Local Docker context `desktop-linux`. No remote Docker/Model Runner overrides.
- Authorized internet access for the official Junie/Qwen Code installers and Docker model registry if components are missing. Allow adequate free disk space for both model downloads. The Qwen Code standalone installer bundles Node.js, so Homebrew and a separate Node.js installation are not required.
- Close IntelliJ IDEA, Air, Junie, Qwen Code and other inference clients before applying configuration. Stop unrelated loaded models manually. Do not send corporate data to an unapproved agent or endpoint.

No sudo, system memory tuning, security-policy changes or container deletion are performed by setup. The explicit `--bootstrap` mode may start Docker Desktop and enable its Model Runner host API. Official installers can update the user shell PATH. Installation uses the current upstream standalone release rather than a pinned version; existing CLI installations are reused and not upgraded.

## Quick start

```bash
git clone https://github.com/ivanhomziak/qwen-optimization-m4.git
cd qwen-optimization-m4
python3 setup.py --self-test
python3 setup.py --check
python3 setup.py --install
```

For an existing checkout, run `git pull --ff-only`. For the experimental MTP implementation, check out the `feat/mtp-96k` branch until it is merged.

`--install` installs selected agent CLIs (Junie and Qwen Code by default) only if missing, downloads missing selected models, configures runtime parameters, performs short local inference tests when runtime configuration needs changing, and updates the selected agent profiles. Existing installed components are reused. The two models are tested sequentially and unloaded after their tests. If the stored runtime configuration already matches, it is not reapplied and the smoke test is skipped unless `--verify` is requested.

```bash
# Standalone Junie only, with both models
python3 setup.py --install --agent junie

# Standalone Qwen Code only, with both models
python3 setup.py --install --agent qwen

# Verify Qwen Code executable and both stored model profiles
python3 setup.py --check --agent qwen

# Install/configure just one model
python3 setup.py --install --model qwen36
python3 setup.py --install --model qwen38

# Reapply configuration without downloads
python3 setup.py --apply

# Explicitly repeat short inference tests
python3 setup.py --apply --verify

# Read-only diagnostics; exit 0 only if all selected stored settings match
python3 setup.py --check

# Preview commands only, no checks or changes
python3 setup.py
```

Use `--apply --pull` to permit missing model downloads without installing agent executables. `--check` verifies selected CLI executables via `--version`; a missing or unusable executable returns nonzero. `--apply` only writes profiles, and reports a missing CLI rather than installing it. `--check` does not load models, run inference, install packages, or write configuration files. It reports UNVERIFIED when stored runtime readback is unavailable; this is not evidence that the runner is misconfigured. It returns nonzero for missing, mismatched, or unverifiable requirements. A failing prerequisite stops the check.

## Experimental MTP mode (96K)

Standard mode remains the default. MTP uses separate model artifacts and separate agent profiles, so a failed MTP test cannot replace the Standard model's runtime configuration. MTP mode always retains the 98,304-token context, one inference slot, Flash Attention, and Q8 K/V cache. Start with two draft tokens. No context reduction or silent fallback is performed.

| Profile | Docker model | Junie custom profile |
| --- | --- | --- |
| Qwen3.6 MTP | `ai/qwen3.6:35b-a3b-mtp-q4_K_M` | `qwen36-mtp-local` |
| Qwen3.8 MTP | `local/qwen3.8:27b-mtp-q4_K_M` (locally packaged) | `qwen38-mtp-local` |

### Qwen3.6: install and verify

Close all agent clients and unload previously active models before switching. Use a Docker Desktop Model Runner build with llama.cpp support for embedded MTP and the runtime flags below. The official Docker Hub [Qwen3.6 tags](https://hub.docker.com/r/ai/qwen3.6/tags) include the MTP-specific 4-bit artifact.

```bash
python3 setup.py --self-test
python3 setup.py --enable-mtp --model qwen36
python3 setup.py --install --enable-mtp --model qwen36
python3 setup.py --check --enable-mtp --model qwen36
```

The install configures these flags:

```text
--parallel 1 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0
--spec-type draft-mtp --spec-draft-n-max 2
```

The script verifies exact stored flags and performs a fresh synthetic Java completion. A successful short test must confirm one slot, 98,304 tokens, and new MTP-specific log statistics with nonzero accepted draft tokens. Missing/rotated logs, unsupported flags, absent weights, or a failed inference stop setup; agent profiles are not written. Runtime settings for the experimental artifact may already have changed. An MTP apply always repeats the smoke test, even when stored settings match. A read-only check validates stored settings only.

Launch the MTP agent with the command printed by setup:

```bash
junie --model custom:qwen36-mtp-local
# Alternatively, after closing Junie:
DMR_API_KEY=not-needed qwen --auth-type openai --model docker.io/ai/qwen3.6:35b-a3b-mtp-q4_K_M
```

### Qwen3.8: automatic Docker packaging (96K)

The Docker Hub Qwen3.8 tag does not explicitly identify embedded MTP. The installer uses a pinned [Bartowski Qwen3.8-27B Q4_K_M GGUF](https://huggingface.co/bartowski/Qwen3.8-27B-GGUF), a community quantization of the original model with embedded MTP tensors. Revision: `f7f782271ce686458a3702c5d9f30d9c1354087c`; expected SHA-256: `880a52af8317974f7b4b064a6bc29ff49e188b91aa218e08eea3078b6b1cc673`. Apache-2.0; review provenance and organizational policy before approving it. This is not a Docker- or Qwen-published MTP artifact. The checksum pins the published bytes, not model quality or safety.

From a new or existing checkout, close all agent clients and run:

```bash
bash bootstrap.sh --model qwen38 --allow-community-model
# Both MTP models, installed and tested sequentially:
bash bootstrap.sh --model both --allow-community-model
```

The bootstrap checks Apple Silicon, Python and Docker Desktop. If Python or Desktop is missing it opens official installation instructions and exits; complete normal installation/license/permissions and rerun. It never uses sudo, changes DNS, bypasses managed policy, accepts licenses on your behalf, or installs a separate inference engine. On an existing Desktop installation it starts Docker if needed and enables Model Runner TCP support via the documented Docker Desktop CLI. It refuses remote overrides or a non-local context. Older builds that lack the required CLI/runtime features must be updated through the approved Docker Desktop update mechanism. Do not start Docker Engine's Linux-only install-runner on macOS.

The script downloads only missing artifacts, resumes partial downloads under `~/Library/Caches/qwen-optimization-m4`, checks GGUF magic and SHA-256, checks free space, and packages via `docker model package --gguf ... local/qwen3.8:27b-mtp-q4_K_M`. It never pushes to a registry. Approximately 40 GiB free is required for a new Qwen3.8 download and local packaging; storage may vary with Docker's disk location and other models. The download remains cached. A checksum mismatch is a hard failure; remove a corrupt partial file manually after inspecting it. Existing registered models are reused, but the MTP smoke test still must pass. An existing tag is not proof of artifact provenance.

To use an already-reviewed local single-file GGUF instead of downloading:

```bash
bash bootstrap.sh --model qwen38 --mtp-gguf /absolute/path/model.gguf --mtp-sha256 YOUR_TRUSTED_SHA256
```

The SHA-256 must come from an independently trusted source; the pinned hash is the default when omitted. If a valid model is already registered, acquisition flags are unnecessary:

```bash
python3 setup.py --install --enable-mtp --model qwen38
python3 setup.py --check --enable-mtp --model qwen38
junie --model custom:qwen38-mtp-local
DMR_API_KEY=not-needed qwen --auth-type openai --model docker.io/local/qwen3.8:27b-mtp-q4_K_M
```

Run only one agent/model at a time. Existing model artifacts, configuration and CLI binaries are reused; verified stored steps report PASSED. The short MTP smoke test intentionally repeats on every MTP install/apply, because stored flags alone cannot prove real draft acceptance. No model is silently removed or downgraded; standard mode remains available using the original setup commands. To install standard fallback artifacts on a clean laptop, run `python3 setup.py --install --model both` separately (additional storage required).

Both models remain experimental at 96K on 32 GiB. Successful short inference is not proof of sustained 96K stability, tool-call correctness or higher throughput. No model or runtime is switched to Ollama or a separate llama.cpp process.

### Compare MTP with Standard mode

Use the same model family, fixed 96K context, Q8 cache, synthetic Java prompt, and one slot. Close all agents and unload any nonselected model first. Record the reported decode rate and MTP draft acceptance as well as macOS Memory Pressure, swap, and thermal behavior.

```bash
# Standard baseline (existing non-MTP artifact)
python3 setup.py --apply --verify --q8-cache --model qwen36
# MTP sweep; run each separately and record the results
python3 setup.py --apply --enable-mtp --model qwen36 --mtp-draft-tokens 1
python3 setup.py --apply --enable-mtp --model qwen36 --mtp-draft-tokens 2
python3 setup.py --apply --enable-mtp --model qwen36 --mtp-draft-tokens 3
python3 setup.py --apply --enable-mtp --model qwen36 --mtp-draft-tokens 4
python3 setup.py --apply --enable-mtp --model qwen36 --mtp-draft-tokens 6
```

Repeat for `qwen38` after packaging its local artifact. Reported decode rate is based on a short synthetic smoke request, not a standardized benchmark; repeat measurements and run representative long-context coding workloads before selecting a setting. Different quantized artifacts may confound comparisons. MTP is not guaranteed to be faster, particularly on MoE or under memory pressure. See [llama.cpp speculative decoding](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md).

### Return to Standard mode

Close agents and unload the MTP artifact first. Standard configurations and model files are preserved; reselect Standard profiles with:

```bash
python3 setup.py --apply --model qwen36
python3 setup.py --apply --model qwen38
# Or install any missing Standard artifact with --install.
```

No automatic model deletion or fallback occurs. Previously installed MTP profiles remain available but are not the Standard selection. In particular, keep only one model resident on Laptop 2.

## Configuration

| Setting | Qwen3.6 | Qwen3.8 |
| --- | --- | --- |
| Docker model | ai/qwen3.6:35b-a3b-q4_K_M | ai/qwen3.8:latest |
| Role | Primary engineering agent | Alternative deep reviewer |
| Default context | 98,304 | 98,304 |
| Parallel slots | 1 | 1 |
| Qwen Code output limit | 8,192 | 8,192 |
| Qwen Code compaction target | 0.50 | 0.50 |
| Qwen Code timeout / stream idle | 600,000 ms | 600,000 ms |
| Qwen Code retries | 1 | 1 |
| Temperature | 0.6 | 0.6 |
| Top-p | 0.95 | 0.95 |
| Junie custom profile | qwen36-local | qwen38-local |
| KV cache | Backend default | Backend default |

The Qwen3.8 tag is the previously used Docker model; `latest` is mutable, so it is not a reproducible digest pin. The context includes input, conversation history, tool results and output.

The script queries stored runtime configuration using `docker model configure show MODEL` when available (with read-only GET fallback for compatible runners). It compares the stored context and complete runtime flag list, rather than the model's maximum context reported by `docker model inspect`. If readback is unavailable on an older runner, it explicitly reports UNVERIFIED and reapplies on install/apply. It never uses an old success receipt as proof of the current config.

When changing a model, the script replaces its runtime flags, unloads selected loaded models first, and validates a new runtime initialization line (`n_slots = 1, n_ctx_slot = 98304`) plus a short synthetic completion. It does not stop unrelated models; it requires them to be stopped manually before setup. A changed log format, rotation or unavailable readback may limit verification. Close all inference clients to avoid races during configuration.

Agent profiles are written after the selected runtime changes/tests finish. JSON files are backed up privately when changed, replaced atomically individually, and not rewritten if already identical. Other provider entries and unrelated settings are preserved. Qwen3.6 is selected by default in Qwen Code when both models are configured. Selecting one model changes its profile and Qwen Code default but does not remove the other model. Existing named Junie profiles are replaced with generated settings. No agent approval or sandbox policies are modified. Strict JSON is required.

Junie profiles are stored at `$JUNIE_HOME/models/qwen36-local.json` and `$JUNIE_HOME/models/qwen38-local.json` (default `~/.junie/models/`). Each uses `apiType: OpenAICompletion`, `maxContextLength: 98304`, and the full loopback endpoint `http://127.0.0.1:12434/engines/v1/chat/completions`. Both Junie model roles inherit their selected model; there is no separate faster model. Junie manages its own output-token budget and compaction.

Qwen Code settings are written to `~/.qwen/settings.json` with `contextWindowSize: 98304` for both selected models, the local API base and AGENTS.md as a context filename. The compaction option requires a compatible agent version. Project or managed settings may override user configuration.

## Start and switch models

### Qwen Code CLI

From the root of an authorized project, with Docker Desktop running and Junie/other inference clients closed:

```bash
DMR_API_KEY=not-needed qwen --auth-type openai --model docker.io/ai/qwen3.6:35b-a3b-q4_K_M
```

To switch to Qwen3.8, close Qwen Code first and unload the previous model if it is still resident:

```bash
docker model ps
docker model unload ai/qwen3.6:35b-a3b-q4_K_M
DMR_API_KEY=not-needed qwen --auth-type openai --model docker.io/ai/qwen3.8:latest
```

Before switching back, close the agent and unload `ai/qwen3.8:latest` if still resident. Only one inference sequence is configured per model; this does not globally prevent two different models from being loaded. Keep one agent/model active at a time.

If `qwen` is not on PATH, use the absolute executable path printed by setup (the official standalone shim defaults to `~/.local/bin/qwen`), or restart the terminal. The placeholder API key is only for the local Docker endpoint; no cloud account is required for local inference. On first run verify the selected model and endpoint and follow normal project-trust and permission prompts. Project/managed settings can override user settings. Do not select an unapproved provider or change managed policies.

Try a synthetic prompt, `Reply with OK. Do not use any tools.`, then check `docker model ps` and `/stats` in the agent. `/compress` requests manual compaction; the 50% automatic threshold is a target, not a hard runtime limit. The setup checks the CLI version and stored settings; the optional Docker smoke test does not exercise Qwen Code's agent loop.

### Resume a Qwen Code session after reconfiguration

In the existing Qwen Code session, use `/compress-fast` if supported by the installed version to trim old tool outputs and thinking blocks without an additional LLM call. This is lossy; important findings and source references should be retained in an approved local checkpoint before discarding detail. Exit normally with `/quit` once the agent has stopped executing tools.

Update this setup checkout separately from the project checkout:

```bash
git pull --ff-only
python3 setup.py --self-test
python3 setup.py --apply --harden
python3 setup.py --check --harden
```

Return to exactly the same authorized project directory, branch and working tree, and resume the last saved session:

```bash
DMR_API_KEY=not-needed qwen --auth-type openai --model docker.io/ai/qwen3.6:35b-a3b-q4_K_M --continue
```

For Qwen3.8, substitute `docker.io/ai/qwen3.8:latest`. Prefer the original model when resuming. Use `--resume` instead of `--continue` to choose a specific saved session, retaining the explicit local model and provider arguments. Session recording must already be enabled and permitted by local retention policy; do not enable or export it for sensitive code without authorization. Resuming restores saved conversation history, not the live KV cache or interrupted tool execution. It does not roll back file changes. Inspect the working-tree diff and existing test reports before continuing; do not repeat already completed or non-idempotent operations blindly.

The new output budget (8192 tokens) can reduce truncation but leaves less room for prompt/history. The 50% compaction target can reduce late compression failures but is not a hard threshold or guarantee. If restored history is still too large, use `/compress-fast` if available, or start a fresh session with an approved compact checkpoint. Work on one failing test class at a time. Never use full Maven logs or entire graph files as context. Junie retains its native output and compression behavior.

References: [Qwen Code session workflows](https://qwenlm.github.io/qwen-code-docs/en/users/common-workflow/), [Commands](https://qwenlm.github.io/qwen-code-docs/en/users/features/commands/).

### Junie CLI

From the root of an authorized project, with Docker Desktop running:

```bash
junie --model custom:qwen36-local
```

For Qwen3.8, close the current agent session, unload Qwen3.6 (if still loaded), then start the other model:

```bash
docker model ps
docker model unload ai/qwen3.6:35b-a3b-q4_K_M
junie --model custom:qwen38-local
```

Before returning to Qwen3.6, close the agent and unload Qwen3.8 if still loaded:

```bash
docker model unload ai/qwen3.8:latest
junie --model custom:qwen36-local
```

If Junie is not yet on PATH, use `~/.local/bin/junie` or the executable path printed by setup. If Junie prompts for onboarding, select the local custom profile. The script does not configure cloud accounts or suppress onboarding. IntelliJ IDEA and Ollama are not required. Graphify and SpecKit are separate project tools, not installed by setup.

## Statuses and validation

Example status output (illustrative, not a measured result):

```text
[VERIFIED] Apple Silicon
[RUNNING] Docker Model Runner / llama.cpp
[ALREADY INSTALLED] ai/qwen3.6:35b-a3b-q4_K_M
[ALREADY INSTALLED] ai/qwen3.8:latest
[ALREADY INSTALLED] Junie CLI
[ALREADY INSTALLED] Qwen Code CLI
[UNCHANGED] ai/qwen3.6:35b-a3b-q4_K_M stored runtime
[SKIPPED] ai/qwen3.6:35b-a3b-q4_K_M smoke test — use --verify to repeat
[CONFIGURED] ai/qwen3.8:latest runtime
[PASSED] ai/qwen3.8:latest — short inference; slots=1, context=98304
```

```bash
docker model ps
docker model logs 2>&1 | grep -E 'n_slots|n_ctx_slot' | tail -10
sysctl vm.swapusage
open -a "Activity Monitor"
```

Test progressively larger approved synthetic prompts or representative tasks. Observe Memory Pressure, swap activity, latency, context errors and tool-call reliability. Qwen3.8 96K may be too demanding for 32 GiB; do not assume both profiles can run simultaneously or that configured capacity means stable inference.

## Security and privacy review

Run the static assessment before using either agent with sensitive repositories:

```bash
python3 setup.py --security-check
python3 setup.py --security-check --agent qwen
python3 setup.py --security-check --agent junie
```

This is separate from the operational `--check`. It reads only selected local agent profiles, does not run agent executables, load models, access the network, read credential stores or session logs, or modify settings. It reports categories, not configuration values, tokens, endpoint URLs, prompts, or source code. The command intentionally exits 2 (review required), even when all inspected fields look appropriate: static configuration cannot establish effective policy or prove absence of unauthorized data egress.

| Control | Assessment |
| --- | --- |
| Qwen Code product usage statistics | Reports explicit boolean setting or unverified |
| Qwen Code OpenTelemetry | Reports explicit boolean setting or unverified |
| Prompt / sensitive span logging | Reports explicit boolean settings or unverified |
| OpenAI API debug logging | Reports explicit boolean setting or unverified |
| Selected Qwen Code and Junie model endpoints | Checks exact expected loopback endpoint and model profile identity |
| Qwen Code user-level MCP declarations and tool permissions | Flags for review; does not determine effective permissions |
| Junie effective statistics sharing, MCP, approval policy | Unverified; administrator review |
| Docker Desktop analytics, extensions, updates, logs, network egress | Requires separate administrator review |

`CONFIGURED OFF` means an explicit false in the inspected JSON, not a proven runtime state. Missing or unsupported fields are `UNVERIFIED`, not presumed safe. Project settings, managed settings, CLI flags and environment overrides may take precedence. Check the installed version's documentation. This assessment does not detect all external services or inspect live traffic.

### Opt-in local agent hardening

For an explicitly authorized local development environment, close all agent sessions before applying:

```bash
python3 setup.py --self-test
python3 setup.py --apply --harden
python3 setup.py --check --harden
python3 setup.py --security-check
```

For a new installation use `python3 setup.py --install --harden`. The usual `--agent`, `--model`, `--context` and `--q8-cache` choices still apply. Use the actual desired context and cache profile; the default is 96K and backend-default cache for both models. Like ordinary apply/install, this can reconfigure the selected Docker Model Runner profiles and test them sequentially if runtime settings differ. The final security check intentionally exits 2, because approval and effective network enforcement cannot be established from files alone.

Hardening merges the documented Qwen Code `tools.approvalMode: "default"` (preserves an existing stricter `plan` mode) into the selected user settings, and Junie's `model: "custom:qwen36-local"` (or selected single model) and `brave: false` into `~/.junie/config.json`. Both Junie model profiles and Qwen Code provider profiles retain the selected local endpoint. Changes use the existing private backup and atomic per-file writer. The Junie hardening path supports the default Junie home only; custom locations require administrator review.

Unrelated provider entries, MCP declarations, tool exclusions, hooks, telemetry, audit configuration and update policy are preserved. No managed security files, credentials, firewall, EDR, DLP, system proxies, or project trust controls are modified. An existing corporate policy takes precedence; do not use this mode to override it. The updated security check flags additional provider declarations and reports stored approval defaults, not effective approvals.

Before processing confidential data, have the security team confirm the installed agent versions honor these defaults and enforce approved egress and tool permissions. In particular, Junie documentation notes that built-in JetBrains AI models may be used for summarization if available; a local custom profile does not prove that every helper invocation stays local. Do not select a cloud provider if it is not approved. Qwen Code's model picker may persist a separate endpoint selection; a conflicting stored endpoint is reported for review rather than silently overwritten.

References: [Qwen Code settings](https://qwenlm.github.io/qwen-code-docs/en/users/configuration/settings/), [Junie config.json](https://junie.jetbrains.com/docs/junie-cli-configuration.html), [Junie custom models](https://junie.jetbrains.com/docs/custom-llm-models.html).

### Reviewable Qwen Code privacy configuration

The file [config/qwen-privacy.example.json](config/qwen-privacy.example.json) is a JSON fragment for a personal or explicitly approved test environment whose policy permits opting out of optional vendor statistics and diagnostic logging. It is not a full settings file and is not automatically applied by setup.

For an authorized deployment, the administrator should review the fragment against the installed agent version and existing configuration, then merge the approved fields into `~/.qwen/settings.json` through the organization's configuration management. Preserve unrelated model profiles, security settings, permissions, and required corporate logging. In particular, do not disable OpenTelemetry if it is required for organizational audit. Restart the agent and use `python3 setup.py --security-check --agent qwen` to inspect the stored values.

The fragment does not prevent network access, eliminate local session records, guarantee that no data is sent, or override managed configuration. Verify helper models (including compaction, advisor, vision, and fallback routes when supported), provider settings, MCP, extensions, hooks, and actual egress separately. A configured loopback main model is not evidence that every helper call stays local.

Junie has a separate documented anonymous-statistics CLI option, not a model-profile JSON field. Its approved value must be selected by the administrator. Docker Desktop analytics and Graphify/SpecKit external integrations are also controlled separately. Do not copy Qwen Code fields into Junie profiles. Required security monitoring, EDR, DLP, audit, and security updates must remain intact.

### Required controls for financial or regulated environments

- Obtain written organizational approval for the specific agent, version, model, data classification and use case before processing nonpublic code.
- Have the security team review optional vendor analytics and sensitive-content logging separately from mandatory corporate audit. Apply only administrator-approved settings through the organization's configuration management.
- Enforce approved provider and MCP allowlists, network egress policy, filesystem isolation, least privilege and human approval externally. Loopback inference alone is insufficient.
- Do not expose production credentials, customer data, payment systems, production databases or unrestricted infrastructure tools to the agent.
- Review dependencies, installer provenance, extensions, updates, session storage and retention. Use approved synthetic data for validation and verify actual egress through authorized security testing.
- Preserve corporate EDR, DLP, audit, monitoring, managed policies and security updates. Never bypass these controls.
- Treat generated output as untrusted until reviewed and verified by approved deterministic checks.

Neither `--install`, `--apply`, nor `--harden` changes the telemetry or monitoring controls. This repository does not certify DORA compliance or guarantee zero egress. It is not a substitute for organizational risk assessment.

References: [Qwen Code settings](https://qwenlm.github.io/qwen-code-docs/en/users/configuration/settings/), [Junie CLI reference](https://junie.jetbrains.com/docs/parameters.html).

## Recovery

Close all clients first. Use the same context on the runner and both agent profiles for each model.

```bash
# Reduce only Qwen3.8 to 64K, leave Qwen3.6 at 96K
python3 setup.py --apply --model qwen38 --context 65536

# Reduce both models to 64K
python3 setup.py --apply --context 65536

# Experimental quantized KV cache, on Qwen3.8 only
python3 setup.py --apply --model qwen38 --q8-cache

# Restore default 96K and default cache flags for both
python3 setup.py --apply
```

Other supported contexts: 32768 and 49152. The Q8 option passes `--flash-attn on --cache-type-k q8_0 --cache-type-v q8_0`; support is not guaranteed. Omitting it replaces these explicit flags with the default profile flags.

If installation or smoke tests fail, runner configuration may already have changed; profile writes are not a multi-file transaction. Use `--check` and reapply the desired context or restore previously saved JSON backups. If you selected only one agent, synchronize the other before using it. Docker VM resource limits remain manual (4 GiB VM memory and 60-second Resource Saver are a starting point if compatible with your container workloads; not inference memory limits).

## References

- [Docker Model Runner configuration](https://docs.docker.com/ai/model-runner/configuration/)
- [Docker Model Runner configure show implementation](https://github.com/docker/model-runner/blob/main/cmd/cli/commands/configure_show.go)
- [Qwen3.8 Docker model](https://hub.docker.com/r/ai/qwen3.8)
- [Qwen Code official installation](https://github.com/QwenLM/qwen-code/blob/main/docs/users/quickstart.md)
- [Qwen Code settings](https://qwenlm.github.io/qwen-code-docs/en/users/configuration/settings/)
- [Junie custom models](https://junie.jetbrains.com/docs/custom-llm-models.html)

Validation: built-in self-tests cover configuration merging, both model profiles, stored runtime matching, installer command selection with mocks, CLI status, launch command construction, static privacy-field and endpoint validation, and temporary-file backup/concurrent-change detection. Physical MacBook Air M4 installation/inference, agent tool calling and full 96K stress testing are still required.
