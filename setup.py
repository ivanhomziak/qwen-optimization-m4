#!/usr/bin/env python3
"""Install Junie CLI and configure Qwen3.6 on an authorized local macOS runner."""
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
JUNIE_HOME = Path(os.environ.get("JUNIE_HOME") or str(Path.home() / ".junie")).expanduser().absolute()
JUNIE_PROFILE = JUNIE_HOME / "models" / "qwen36-local.json"
JUNIE_INSTALLER = "https://junie.jetbrains.com/install.sh"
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

def read_settings(path=SETTINGS):
    if path.is_symlink():
        raise ValueError(f"Refusing to replace a symlinked file: {path}")
    raw = path.read_bytes() if path.exists() else None
    original = json.loads(raw) if raw is not None else {}
    if not isinstance(original, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return raw, original

def save_settings(raw, cfg, path=SETTINGS):
    current = path.read_bytes() if path.exists() else None
    if path.is_symlink() or current != raw:
        raise RuntimeError(f"{path} changed during setup; close agent clients and retry")
    if raw is not None and json.loads(raw) == cfg:
        print(f"{path} already matches; no write needed.")
        return
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    backup = None
    if raw is not None:
        fd, backup = tempfile.mkstemp(prefix=path.name + ".backup-", dir=path.parent)
        with os.fdopen(fd, "wb") as file:
            file.write(raw)
        print(f"Settings backup: {backup}")
    fd, temp = tempfile.mkstemp(prefix=".settings-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(cfg, file, indent=2, ensure_ascii=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)
    print(f"Updated {path}")

def junie_profile(context):
    # Both roles inherit the same endpoint/model; no second model download.
    # Leave output-token budgeting to Junie rather than overriding its requests.
    return {
        "id": MODEL_ID,
        "displayName": f"Qwen3.6 Local {context // 1024}K",
        "providerName": "Docker Model Runner",
        "baseUrl": BASE + "/chat/completions",
        "apiType": "OpenAICompletion",
        "maxContextLength": context,
        "temperature": 0.6,
        "extraBody": {"top_p": 0.95},
    }

def find_junie():
    existing = shutil.which("junie")
    if existing:
        return existing
    candidate = Path.home() / ".local" / "bin" / "junie"
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    return None

def ensure_junie():
    binary = find_junie()
    if not binary:
        print("Installing Junie CLI using the official JetBrains installer...", flush=True)
        with tempfile.TemporaryDirectory(prefix="junie-install-") as directory:
            installer = str(Path(directory) / "install.sh")
            subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location",
                            "--proto", "=https", "--proto-redir", "=https",
                            "--connect-timeout", "20", "--max-time", "180",
                            "--output", installer, JUNIE_INSTALLER], check=True, timeout=190)
            subprocess.run(["/bin/bash", installer], check=True, timeout=900)
        binary = find_junie()
        if not binary:
            raise RuntimeError("Junie installer completed but executable was not found; inspect installer output")
    version = run(binary, "--version", timeout=60)
    print("Junie CLI:", (version.stdout or version.stderr).strip())
    return binary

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
    for context in (32768, 49152, 65536, 98304):
        j = junie_profile(context)
        assert j["id"] == MODEL_ID
        assert j["baseUrl"] == BASE + "/chat/completions"
        assert j["apiType"] == "OpenAICompletion"
        assert j["maxContextLength"] == context
        assert "apiKey" not in j
        assert "primaryModel" not in j and "fasterModel" not in j
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "profile.json"
        save_settings(None, junie_profile(65536), path)
        raw, value = read_settings(path)
        assert value == junie_profile(65536)
        save_settings(raw, value, path)
        assert not list(path.parent.glob("profile.json.backup-*"))
        save_settings(raw, junie_profile(98304), path)
        assert len(list(path.parent.glob("profile.json.backup-*"))) == 1
        assert read_settings(path)[1] == junie_profile(98304)
        try:
            save_settings(raw, value, path)
        except RuntimeError:
            pass
        else:
            raise AssertionError("Concurrent change was not detected")
    print("Configuration and temporary-file self-tests passed (no Docker or user settings writes).")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true", help="apply after closing all agent sessions")
    mode.add_argument("--self-test", action="store_true", help="test configuration and temporary files")
    mode.add_argument("--install", action="store_true", help="install Junie CLI if missing, pull model if missing, and apply")
    parser.add_argument("--context", type=int, choices=[32768, 49152, 65536, 98304],
                        default=98304)
    parser.add_argument("--pull", action="store_true", help="download model if missing")
    parser.add_argument("--agent", choices=["both", "junie", "qwen"], default="both",
                        help="configure both agent profiles (default), Junie only, or Qwen Code only")
    parser.add_argument("--q8-cache", action="store_true",
                        help="experimental quantized K/V cache with flash attention")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    configure_junie = args.agent in ("both", "junie")
    configure_qwen = args.agent in ("both", "qwen")
    flags = ["--parallel", "1"]
    if args.q8_cache:
        flags += ["--flash-attn", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
    command = ["--context-size", str(args.context), MODEL, "--", *flags]
    print("Target: Docker Desktop / native llama.cpp Metal")
    print("docker model configure " + " ".join(command))
    if configure_qwen:
        print(f"Qwen Code: {SETTINGS}; context={args.context}; compaction=0.65; output=4096")
    if configure_junie:
        print(f"Junie: {JUNIE_PROFILE}; context={args.context}; model=custom:qwen36-local")
    if not (args.apply or args.install):
        print("Dry run: no changes. Close model clients, then use --install or --apply.")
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
    if configure_qwen:
        raw, original = read_settings()
        cfg = profile(original, args.context)
    if configure_junie:
        junie_raw, _ = read_settings(JUNIE_PROFILE)
        junie_cfg = junie_profile(args.context)
    status = docker("status").stdout
    if not re.search(r"llama\.cpp\s+Running", status, re.I):
        raise RuntimeError("Native llama.cpp runner not reported running; inspect docker model status")
    try:
        models = api("/models")["data"]
    except Exception as exc:
        raise RuntimeError("Enable Docker Desktop Model Runner TCP support on port 12434") from exc
    if not any(m.get("id") == MODEL_ID for m in models):
        if not (args.pull or args.install):
            raise RuntimeError(f"Model missing; rerun with --install or --apply --pull ({MODEL})")
        print("Downloading model (large transfer)...", flush=True)
        docker("pull", MODEL, timeout=7200)
        if not any(m.get("id") == MODEL_ID for m in api("/models")["data"]):
            raise RuntimeError("Downloaded model ID does not match expected API model ID")
    binary = None
    if configure_junie:
        binary = ensure_junie() if args.install else find_junie()
        if not binary:
            print("Junie CLI is not installed; profile will be written. Use --install to install it.")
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
        if configure_qwen:
            save_settings(raw, cfg)
        if configure_junie:
            save_settings(junie_raw, junie_cfg, JUNIE_PROFILE)
    except Exception:
        print("Runner or agent settings may have changed; inspect backups and reapply a known profile.",
              file=sys.stderr)
        print("To return to 64K, close clients and rerun with --apply --context 65536.",
              file=sys.stderr)
        raise
    print("Setup complete.")
    if configure_qwen:
        print("Qwen Code: restart the agent before use (IDE only if using Air).")
    if configure_junie:
        import shlex
        print("Junie: from an authorized project directory, run:")
        print(f"  {shlex.quote(binary or 'junie')} --model custom:qwen36-local")
    print("Short inference is verified, not full-context stability. Monitor Activity Monitor.")

if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        # Do not dump settings, API bodies or full logs into the terminal.
        print(f"Setup failed: {exc}", file=sys.stderr)
        sys.exit(1)
