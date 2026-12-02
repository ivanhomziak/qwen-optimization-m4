# Qwen optimization — MacBook Air M4

Configure Qwen3.6 35B-A3B Q4_K_M for local coding agents with Docker Desktop Model Runner (native llama.cpp/Metal) and standalone Junie CLI (no IntelliJ IDEA, Air, Ollama or Junie Local required). Qwen Code configuration remains supported.

**96K is experimental on 32 GiB unified memory.** A successful short inference does not validate a full 96K workload. Use only in an environment authorized for local AI processing.

## Prerequisites

- Apple Silicon macOS, 32 GiB or more for the 96K profile.
- Python 3 and Docker Desktop with Model Runner enabled, host TCP port 12434 available on loopback.
- Local Docker context: `desktop-linux`. No remote Docker/Model Runner environment overrides.
- Docker Desktop must already be installed, started and authorized for local AI processing; its Model Runner and host TCP access must be enabled. The script does not change managed Docker Desktop settings.
- Internet access to the official JetBrains installer and Docker model registry on first installation. Junie CLI is installed automatically; Qwen Code is optional and its executable is not installed by this script.
- Close all agent sessions and model clients before applying configuration. Stop any other loaded models manually if memory is constrained.

## Quick start

```bash
git clone https://github.com/ivanhomziak/qwen-optimization-m4.git
cd qwen-optimization-m4
python3 setup.py --self-test
python3 setup.py --install
```

The repository is private; authenticate to GitHub first. `--install` installs Junie CLI from the official JetBrains installer if missing, downloads Qwen3.6 if missing, applies the 96K runner profile, smoke-tests inference, and writes both Junie and Qwen Code configuration profiles. It does not install a second model or run the IDE.

For a standalone Junie-only configuration (leaves existing Qwen Code settings untouched):

```bash
python3 setup.py --install --agent junie
```

For an already installed model and agent, use `python3 setup.py --apply` to reconfigure without installing/downloading. `--apply --pull` explicitly permits a model download.

After successful installation, from the root of an authorized project:

```bash
junie --model custom:qwen36-local
```

If the installer added Junie to `~/.local/bin` but the current shell has not reloaded PATH:

```bash
~/.local/bin/junie --model custom:qwen36-local
```

The script also prints the resolved executable path. If Junie prompts for onboarding, select the local custom profile; the script does not configure cloud accounts, alter approval policies, or suppress onboarding.

Run `python3 setup.py` without flags for a read-only preview. No sudo, system memory tuning, security changes or container deletion are performed.

## Configuration

| Setting | Default |
| --- | --- |
| Model | ai/qwen3.6:35b-a3b-q4_K_M |
| Context | 98,304 tokens (96 Ki tokens, including input and output) |
| Concurrent inference slots | 1 |
| Qwen Code output token limit | 4,096 |
| Qwen Code auto-compaction target | 0.65 |
| Junie output budgeting / compaction | Managed by Junie |
| Temperature | 0.6 |
| Top-p | 0.95 |
| Request and idle timeout | 600,000 ms |
| Retries | 1 |
| API base | http://127.0.0.1:12434/engines/v1 |

The script replaces the target model's Docker runtime flags with the selected profile, unloads only that model, tests a synthetic local request, and checks for a fresh llama.cpp initialization line confirming the slot count and context. If the log format or log retention differs, verification can fail even when inference works.

When Qwen Code configuration is selected, it atomically updates the user-level `~/.qwen/settings.json`, keeping unrelated provider entries and configuration keys. It creates a private backup if the existing file changes, consolidates duplicate entries for this model ID, selects Qwen3.6 as the default OpenAI-compatible provider, and adds AGENTS.md to the context filenames. It does not change agent approval or sandbox settings. Strict JSON is required; JSON with comments or trailing commas must be corrected manually before setup.

For Junie it writes `$JUNIE_HOME/models/qwen36-local.json` (default `~/.junie/models/qwen36-local.json`) with `maxContextLength: 98304`, `apiType: OpenAICompletion`, and the full loopback `/engines/v1/chat/completions` endpoint. Both primary and faster model roles inherit the same local model. The named profile is replaced with the generated configuration, with a private backup if changed; other profiles remain untouched. Existing Junie binaries are reused. The script leaves Junie's output-token budgeting and compaction to the agent.

The auto-compaction option requires a compatible Qwen Code version. Project-level settings or managed configuration may override user settings. Restart any affected agent and create a fresh session after applying. IntelliJ IDEA is needed only if you choose to use Air inside the IDE.

## Validation

```bash
docker model ps
docker model logs 2>&1 | grep -E 'n_slots|n_ctx_slot' | tail -10
sysctl vm.swapusage
open -a "Activity Monitor"
```

Expected initialization: `n_slots = 1, n_ctx_slot = 98304`.

Test a short task first, then progressively larger approved synthetic prompts or representative tasks. Observe Memory Pressure, swap activity, latency, context errors and tool-call reliability. Do not equate reported capacity with successful long-context processing.

## Recovery

If 96K is unstable, close all model clients and restore the known 64K profile:

```bash
python3 setup.py --apply --context 65536
```

For lower memory use try `--context 49152` or `--context 32768`. An optional experimental cache profile is available:

```bash
python3 setup.py --apply --q8-cache
```

This passes `--flash-attn on --cache-type-k q8_0 --cache-type-v q8_0`; backend/model compatibility is not guaranteed. Omitting the option on a subsequent apply removes those explicit flags.

If verification fails, runner configuration may already have changed. Agent profiles are written only after runtime validation; if a profile write fails, the other profile may already have been updated. Reapply the same context to both profiles to avoid mismatches. If `--agent junie` or `--agent qwen` was used, update the other agent before using it with this runner. Reapply the 64K profile or manually restore the previous runner flags. To restore the exact previous Qwen Code settings, copy the backup path printed by the script back to `~/.qwen/settings.json` while Qwen Code is stopped. Junie profiles can likewise be restored from their printed backup paths. If no settings file existed previously, remove only the newly created file after confirming you no longer need it.

Docker VM resource limits and Resource Saver remain manual: for the previously tested 32 GiB setup, start with 4 GiB VM memory and a 60-second idle threshold if appropriate for your containers. Increase VM memory if your development/test workloads require it. These limits are distinct from native Metal inference memory.

## References

- [Docker Model Runner configuration](https://docs.docker.com/ai/model-runner/configuration/)
- [Docker Model Runner setup](https://docs.docker.com/ai/model-runner/get-started/)
- [Qwen Code settings](https://qwenlm.github.io/qwen-code-docs/en/users/configuration/settings/)
- [Qwen Code model providers](https://qwenlm.github.io/qwen-code-docs/en/users/configuration/model-providers/)

- [Junie CLI Quickstart](https://junie.jetbrains.com/docs/junie-cli.html)
- [Junie custom models](https://junie.jetbrains.com/docs/custom-llm-models.html)

Validation status: self-tests cover configuration merging, Junie profiles, temporary-file backup and concurrent-change detection. Execution on a physical M4, Junie tool calling and long-context stress testing remain to be performed.
