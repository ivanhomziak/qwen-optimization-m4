# Qwen optimization — MacBook Air M4

Configure Qwen3.6 35B-A3B Q4_K_M for local coding agents with Docker Desktop Model Runner (native llama.cpp/Metal) and Qwen Code in JetBrains Air.

**96K is experimental on 32 GiB unified memory.** A successful short inference does not validate a full 96K workload. Use only in an environment authorized for local AI processing.

## Prerequisites

- Apple Silicon macOS, 32 GiB or more for the 96K profile.
- Python 3 and Docker Desktop with Model Runner enabled, host TCP port 12434 available on loopback.
- Local Docker context: `desktop-linux`. No remote Docker/Model Runner environment overrides.
- Qwen Code installed through JetBrains Air (or separately).
- Close all agent sessions and model clients before applying configuration. Stop any other loaded models manually if memory is constrained.

## Quick start

```bash
git clone https://github.com/ivanhomziak/qwen-optimization-m4.git
cd qwen-optimization-m4
python3 setup.py --self-test
python3 setup.py --apply
```

The repository is private; authenticate to GitHub first. If the model is not installed, explicitly allow a large model download:

```bash
python3 setup.py --apply --pull
```

Run `python3 setup.py` without flags for a read-only preview. No sudo, system memory tuning, security changes or container deletion are performed.

## Configuration

| Setting | Default |
| --- | --- |
| Model | ai/qwen3.6:35b-a3b-q4_K_M |
| Context | 98,304 tokens (96 Ki tokens, including input and output) |
| Concurrent inference slots | 1 |
| Output token limit | 4,096 |
| Auto-compaction target | 0.65 |
| Temperature | 0.6 |
| Top-p | 0.95 |
| Request and idle timeout | 600,000 ms |
| Retries | 1 |
| API base | http://127.0.0.1:12434/engines/v1 |

The script replaces the target model's Docker runtime flags with the selected profile, unloads only that model, tests a synthetic local request, and checks for a fresh llama.cpp initialization line confirming the slot count and context. If the log format or log retention differs, verification can fail even when inference works.

It then atomically updates the user-level `~/.qwen/settings.json`, keeping unrelated provider entries and configuration keys. It creates a private backup if the existing file changes, consolidates duplicate entries for this model ID, selects Qwen3.6 as the default OpenAI-compatible provider, and adds AGENTS.md to the context filenames. It does not change agent approval or sandbox settings. Strict JSON is required; JSON with comments or trailing commas must be corrected manually before setup.

The auto-compaction option requires a compatible Qwen Code version. Project-level settings or managed configuration may override user settings. Restart IntelliJ IDEA and create a fresh Qwen Code session in Air after applying.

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

If verification fails, the runner configuration may already have changed, but the script does not intentionally write Qwen settings before runtime validation. Reapply the 64K profile or manually restore the previous runner flags. To restore the exact previous Qwen Code settings, copy the backup path printed by the script back to `~/.qwen/settings.json` while Qwen Code is stopped. If no settings file existed previously, remove only the newly created file after confirming you no longer need it.

Docker VM resource limits and Resource Saver remain manual: for the previously tested 32 GiB setup, start with 4 GiB VM memory and a 60-second idle threshold if appropriate for your containers. Increase VM memory if your development/test workloads require it. These limits are distinct from native Metal inference memory.

## References

- [Docker Model Runner configuration](https://docs.docker.com/ai/model-runner/configuration/)
- [Docker Model Runner setup](https://docs.docker.com/ai/model-runner/get-started/)
- [Qwen Code settings](https://qwenlm.github.io/qwen-code-docs/en/users/configuration/settings/)
- [Qwen Code model providers](https://qwenlm.github.io/qwen-code-docs/en/users/configuration/model-providers/)

Validation status: configuration merge self-test is included; execution on a physical M4 and long-context stress testing remain to be performed.
