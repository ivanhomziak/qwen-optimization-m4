#!/usr/bin/env python3
"""Configure a local Qwen3.6 Docker Model Runner + Qwen Code profile on macOS."""
import argparse
import copy
import datetime
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request

MODEL = "ai/qwen3.6:35b-a3b-q4_K_M"
MODEL_ID = "docker.io/" + MODEL
BASE = "http://127.0.0.1:12434/engines/v1"
SETTINGS = Path.home() / ".qwen" / "settings.json"
# Never proxy local prompts or follow HTTP redirects.
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None

HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())

def run(*args, timeout=60, check=True):
    return subprocess.run(args, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, timeout=timeout, check=check)

def docker(*args, **kwargs):
    return run("docker", "model", *args, **kwargs)

def api(path, payload=None, timeout=30):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(BASE + path, data=data,
                                 headers={"Content-Type": "application/json"})
    with HTTP.open(req, timeout=timeout) as response:
        return json.load(response)

def obj(parent, key):
    value = parent.setdefault(key, {})
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be a JSON object")
    return value

def profile(original, context):
    cfg = copy.deepcopy(original)
    obj(cfg, "env")["DMR_API_KEY"] = "not-needed"
    ctx = obj(cfg, "context")
    names = ctx.get("fileName", ["AGENTS.md"])
    if isinstance(names, str):
        names = [names]
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise ValueError("context.fileName must be a string or list of strings")
    ctx["fileName"] = list(dict.fromkeys(names + ["AGENTS.md"]))
    ctx["autoCompactThreshold"] = 0.65
    providers = obj(cfg, "modelProviders")
    entries = providers.setdefault("openai", [])
    if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
        raise ValueError("modelProviders.openai must be a list of objects")
    aliases = {MODEL, MODEL_ID}
    matches = [e for e in entries if e.get("id") in aliases]
    # Duplicate IDs cannot reliably represent independent backend contexts.
    entry = copy.deepcopy(matches[0]) if matches else {}
    entry.update(id=MODEL_ID, name=f"Qwen3.6 Local {context // 1024}K",
                 envKey="DMR_API_KEY", baseUrl=BASE)
    gen = obj(entry, "generationConfig")
    gen.update(timeout=600000, streamIdleTimeoutMs=600000, maxRetries=1,
               contextWindowSize=context)
    obj(gen, "samplingParams").update(temperature=0.6, top_p=0.95, max_tokens=4096)
    # Replace only this model; preserve all other provider entries.
    new_entries = []
    inserted = False
    for old in entries:
        if old.get("id") in aliases:
            if not inserted:
                new_entries.append(entry)
                inserted = True
        else:
            new_entries.append(old)
    if not inserted:
        new_entries.append(entry)
    providers["openai"] = new_entries
    obj(obj(cfg, "security"), "auth")["selectedType"] = "openai"
    obj(cfg, "model")["name"] = MODEL_ID
    return cfg

def read_settings():
    if SETTINGS.is_symlink():
        raise ValueError("Refusing to replace a symlinked settings.json")
    raw = SETTINGS.read_bytes() if SETTINGS.exists() else None
    original = json.loads(raw) if raw is not None else {}
    if not isinstance(original, dict):
        raise ValueError("settings.json must contain a JSON object")
    return raw, original

def save_settings(raw, cfg):
    current = SETTINGS.read_bytes() if SETTINGS.exists() else None
    if SETTINGS.is_symlink() or current != raw:
        raise RuntimeError("settings.json changed during setup; close Qwen Code and retry")
    if raw is not None and json.loads(raw) == cfg:
        print("Qwen Code settings already match; no write needed.")
        return
    SETTINGS.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    backup = None
    if raw is not None:
        fd, backup = tempfile.mkstemp(prefix="settings.json.backup-", dir=SETTINGS.parent)
        with os.fdopen(fd, "wb") as file:
            file.write(raw)
        print(f"Settings backup: {backup}")
    fd, temp = tempfile.mkstemp(prefix=".settings-", dir=SETTINGS.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(cfg, file, indent=2, ensure_ascii=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp, SETTINGS)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)
    print(f"Updated {SETTINGS}")

def self_test():
    original = {"env": {"KEEP": "yes"}, "context": {"fileName": "QWEN.md"},
                "modelProviders": {"openai": [
                    {"id": MODEL_ID, "generationConfig": {"customHeaders": {"X": "y"}}},
                    {"id": MODEL}, {"id": "other"}], "other": [{"id": "x"}]},
                "tools": {"sentinel": True}}
    result = profile(original, 98304)
    assert len(result["modelProviders"]["openai"]) == 2
    assert result["modelProviders"]["openai"][1]["id"] == "other"
    assert result["modelProviders"]["other"] == original["modelProviders"]["other"]
    assert result["tools"] == original["tools"]
    assert result["env"]["KEEP"] == "yes"
    assert result["context"]["fileName"] == ["QWEN.md", "AGENTS.md"]
    assert result["modelProviders"]["openai"][0]["generationConfig"]["contextWindowSize"] == 98304
    assert result["modelProviders"]["openai"][0]["generationConfig"]["customHeaders"] == {"X": "y"}
    assert profile(result, 98304) == result
    assert original["context"]["fileName"] == "QWEN.md"
    assert profile({}, 65536)["model"]["name"] == MODEL_ID
    print("Configuration self-test passed (no Docker or file writes).")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true", help="apply after closing all agent sessions")
    mode.add_argument("--self-test", action="store_true", help="test pure configuration merge")
    parser.add_argument("--context", type=int, choices=[32768, 49152, 65536, 98304],
                        default=98304)
    parser.add_argument("--pull", action="store_true", help="download model if missing")
    parser.add_argument("--q8-cache", action="store_true",
                        help="experimental quantized K/V cache with flash attention")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    flags = ["--parallel", "1"]
    if args.q8_cache:
        flags += ["--flash-attn", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
    command = ["--context-size", str(args.context), MODEL, "--", *flags]
    print("Target: Docker Desktop / native llama.cpp Metal / Qwen Code")
    print("docker model configure " + " ".join(command))
    print(f"Qwen Code: {SETTINGS}; context={args.context}; compaction=0.65; output=4096")
    if not args.apply:
        print("Dry run: no changes. Close IntelliJ/Air and other model clients, then use --apply.")
        return
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("Run on Apple Silicon macOS")
    if os.geteuid() == 0:
        raise RuntimeError("Run as your regular user, without sudo")
    if not shutil.which("docker"):
        raise RuntimeError("Install and start Docker Desktop with Model Runner enabled")
    # Reject explicit remote overrides rather than modifying a remote runner.
    for key in ("DOCKER_HOST", "DOCKER_CONTEXT", "MODEL_RUNNER_HOST", "MODEL_RUNNER_CONTEXT"):
        if os.environ.get(key):
            raise RuntimeError(f"Unset {key} after verifying you are using local Docker Desktop")
    if run("docker", "context", "show").stdout.strip() != "desktop-linux":
        raise RuntimeError("Select the local Docker Desktop context: docker context use desktop-linux")
    memory = int(run("sysctl", "-n", "hw.memsize").stdout.strip())
    print(f"Physical memory: {memory / 1024**3:.0f} GiB")
    if memory < 32 * 1024**3 and args.context == 98304:
        raise RuntimeError("96K profile targets a 32 GiB or larger Mac; choose 64K or less")
    if args.context == 98304:
        print("WARNING: 96K is experimental on 32 GiB. Monitor memory pressure and swap.")
    raw, original = read_settings()
    cfg = profile(original, args.context)
    status = docker("status").stdout
    if not re.search(r"llama\.cpp\s+Running", status, re.I):
        raise RuntimeError("Native llama.cpp runner not reported running; inspect docker model status")
    try:
        models = api("/models")["data"]
    except Exception as exc:
        raise RuntimeError("Enable Docker Desktop Model Runner TCP support on port 12434") from exc
    if not any(m.get("id") == MODEL_ID for m in models):
        if not args.pull:
            raise RuntimeError(f"Model missing; rerun with --apply --pull ({MODEL})")
        print("Downloading model (large transfer)...", flush=True)
        docker("pull", MODEL, timeout=7200)
        if not any(m.get("id") == MODEL_ID for m in api("/models")["data"]):
            raise RuntimeError("Downloaded model ID does not match expected API model ID")
    print("Currently loaded models (other models are not stopped):")
    print(docker("ps").stdout.strip())
    print("Unloading target model; all target clients must be closed.", flush=True)
    unloaded = docker("unload", MODEL, check=False)
    if unloaded.returncode and "no such model(s) running" not in (
            unloaded.stdout + unloaded.stderr).lower():
        raise RuntimeError("Could not unload target model; inspect docker model ps")
    # Capture pre-change initialization lines to distinguish fresh runtime evidence.
    before = docker("logs", timeout=60)
    pattern = r"n_slots\s*=\s*(\d+).*?n_ctx_slot\s*=\s*(\d+)"
    prior = re.findall(pattern, before.stdout + before.stderr)
    print("Applying runner configuration...", flush=True)
    docker("configure", *command)
    try:
        print("Running a short synthetic local inference test...", flush=True)
        started = datetime.datetime.now()
        response = api("/chat/completions", {
            "model": MODEL_ID, "messages": [{"role": "user", "content": "Reply with OK."}],
            "max_tokens": 512, "stream": False}, timeout=600)
        choices = response.get("choices", [])
        if not choices or not isinstance(choices[0].get("message"), dict):
            raise RuntimeError("Unexpected completion response")
        message = choices[0]["message"]
        if not (message.get("content") or message.get("reasoning_content")):
            raise RuntimeError("Empty completion")
        print(f"Smoke response received in {(datetime.datetime.now()-started).total_seconds():.1f}s")
        after = docker("logs", timeout=60)
        actual = re.findall(pattern, after.stdout + after.stderr)
        if len(actual) <= len(prior) or actual[-1] != ("1", str(args.context)):
            raise RuntimeError("Fresh n_slots=1 / n_ctx_slot confirmation not found; inspect runner logs")
        print(f"Confirmed n_slots=1, n_ctx_slot={args.context}")
        save_settings(raw, cfg)
    except Exception:
        print("Runner may have changed; Qwen settings are not intentionally changed before validation.",
              file=sys.stderr)
        print("To return to 64K, close clients and rerun with --apply --context 65536.",
              file=sys.stderr)
        raise
    print("Setup complete. Restart IntelliJ IDEA, start a new Air / Qwen Code session.")
    print("Short inference is verified, not full-context stability. Monitor Activity Monitor.")

if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        # Do not dump settings, API bodies or full logs into the terminal.
        print(f"Setup failed: {exc}", file=sys.stderr)
        sys.exit(1)
