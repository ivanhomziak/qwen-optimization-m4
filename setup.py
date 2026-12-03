#!/usr/bin/env python3
"""Install local Qwen3.6/Qwen3.8 profiles on an authorized macOS runner."""
import argparse
import copy
import hashlib
import fcntl
import time
import datetime
import json
import os
from pathlib import Path
import platform
import re
import shutil
import shlex
import subprocess
import sys
import tempfile
import urllib.request
import urllib.parse

MODEL = "ai/qwen3.6:35b-a3b-q4_K_M"
MODEL_ID = "docker.io/" + MODEL
MODELS = {"qwen36": (MODEL, "Qwen3.6"), "qwen38": ("ai/qwen3.8:latest", "Qwen3.8")}
STANDARD_KEYS = ("qwen36", "qwen38")
MTP_KEYS = {"qwen36": "qwen36-mtp", "qwen38": "qwen38-mtp"}
MODELS.update({
    "qwen36-mtp": ("ai/qwen3.6:35b-a3b-mtp-q4_K_M", "Qwen3.6 MTP"),
    "qwen38-mtp": ("local/qwen3.8:27b-mtp-q4_K_M", "Qwen3.8 MTP"),
})
# Qwen3.8 MTP is packaged into Docker Model Runner from a pinned GGUF.
LOCAL_MTP_MODEL = MODELS["qwen38-mtp"][0]
MTP38_URL = "https://huggingface.co/bartowski/Qwen3.8-27B-GGUF/resolve/f7f782271ce686458a3702c5d9f30d9c1354087c/Qwen3.8-27B-Q4_K_M.gguf"
MTP38_SHA256 = "880a52af8317974f7b4b064a6bc29ff49e188b91aa218e08eea3078b6b1cc673"
MTP38_CACHE = Path.home() / "Library" / "Caches" / "qwen-optimization-m4"
DEFAULT_CONTEXT = 98304
QWEN_OUTPUT_TOKENS = 8192
QWEN_COMPACTION_THRESHOLD = 0.50
BASE = "http://127.0.0.1:12434/engines/v1"
SETTINGS = Path.home() / ".qwen" / "settings.json"
JUNIE_USER_CONFIG = Path.home() / ".junie" / "config.json"
JUNIE_HOME = Path(os.environ.get("JUNIE_HOME") or str(Path.home() / ".junie")).expanduser().absolute()
def junie_path(key):
    return JUNIE_HOME / "models" / f"{key}-local.json"
JUNIE_INSTALLER = "https://junie.jetbrains.com/install.sh"
QWEN_INSTALLER = "https://qwen-code-assets.oss-cn-hangzhou.aliyuncs.com/installation/install-qwen-standalone.sh"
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

def api(path, payload=None, timeout=30, base=BASE):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(base + path, data=data,
                                 headers={"Content-Type": "application/json"})
    with HTTP.open(req, timeout=timeout) as response:
        return json.load(response)

def obj(parent, key):
    value = parent.setdefault(key, {})
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be a JSON object")
    return value

def profile(original, context, key="qwen36"):
    model, label = MODELS[key]
    model_id = "docker.io/" + model
    cfg = copy.deepcopy(original)
    obj(cfg, "env")["DMR_API_KEY"] = "not-needed"
    ctx = obj(cfg, "context")
    names = ctx.get("fileName", ["AGENTS.md"])
    if isinstance(names, str):
        names = [names]
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise ValueError("context.fileName must be a string or list of strings")
    ctx["fileName"] = list(dict.fromkeys(names + ["AGENTS.md"]))
    ctx["autoCompactThreshold"] = QWEN_COMPACTION_THRESHOLD
    providers = obj(cfg, "modelProviders")
    entries = providers.setdefault("openai", [])
    if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
        raise ValueError("modelProviders.openai must be a list of objects")
    aliases = {"docker.io/" + model, model}
    if model.endswith(":latest"):
        aliases |= {model[:-7], "docker.io/" + model[:-7]}
    matches = [e for e in entries if e.get("id") in aliases]
    # Duplicate IDs cannot reliably represent independent backend contexts.
    entry = copy.deepcopy(matches[0]) if matches else {}
    entry.update(id=model_id, name=f"{label} Local {context // 1024}K",
                 envKey="DMR_API_KEY", baseUrl=BASE)
    gen = obj(entry, "generationConfig")
    gen.update(timeout=600000, streamIdleTimeoutMs=600000, maxRetries=1,
               contextWindowSize=context)
    obj(gen, "samplingParams").update(temperature=0.6, top_p=0.95, max_tokens=QWEN_OUTPUT_TOKENS)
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
    obj(cfg, "model")["name"] = model_id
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
        report(str(path), "PASSED", "already configured")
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
    report(str(path), "CONFIGURED")

def junie_profile(context, key="qwen36"):
    model, label = MODELS[key]
    # Both roles inherit the same endpoint/model; no separate faster model.
    # Leave output-token budgeting to Junie rather than overriding its requests.
    return {
        "id": "docker.io/" + model,
        "displayName": f"{label} Local {context // 1024}K",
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
    installed = bool(binary)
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
    report("Junie CLI", "PASSED" if installed else "INSTALLED",
           (version.stdout or version.stderr).strip())
    return binary

def find_qwen():
    existing = shutil.which("qwen")
    if existing:
        return existing
    # Official standalone shim and standard Apple Silicon Homebrew location.
    for candidate in (Path.home() / ".local" / "bin" / "qwen",
                      Path("/opt/homebrew/bin/qwen")):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None

def ensure_qwen():
    binary = find_qwen()
    installed = bool(binary)
    if not binary:
        print("Installing Qwen Code via the official standalone installer...", flush=True)
        with tempfile.TemporaryDirectory(prefix="qwen-install-") as directory:
            installer = str(Path(directory) / "install.sh")
            subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location",
                            "--proto", "=https", "--proto-redir", "=https",
                            "--connect-timeout", "20", "--max-time", "180",
                            "--output", installer, QWEN_INSTALLER], check=True, timeout=190)
            # The official standalone archive includes Node.js. Do not silently
            # switch installers or package managers on a failed download.
            subprocess.run(["/bin/bash", installer, "--method", "standalone"],
                           check=True, timeout=900)
        binary = find_qwen()
        if not binary:
            raise RuntimeError("Qwen Code installer completed but executable was not found; inspect installer output")
    version = run(binary, "--version", timeout=60)
    report("Qwen Code CLI", "PASSED" if installed else "INSTALLED",
           (version.stdout or version.stderr).strip())
    return binary

def qwen_launch_command(binary, key):
    # Explicit model and provider selection; placeholder is only for local DMR.
    model = "docker.io/" + MODELS[key][0]
    return "DMR_API_KEY=not-needed " + shlex.join(
        [binary or "qwen", "--auth-type", "openai", "--model", model])

def report_qwen_status(binary):
    if not binary:
        report("Qwen Code CLI", "MISSING", "use --install --agent qwen")
        return False
    try:
        version = run(binary, "--version", timeout=60)
    except (OSError, subprocess.SubprocessError):
        report("Qwen Code CLI", "FAILED", "version check failed")
        return False
    report("Qwen Code CLI", "PASSED", (version.stdout or version.stderr).strip())
    return True

def report(component, state, detail=""):
    print(f"[{state}] {component}" + (f" — {detail}" if detail else ""), flush=True)

def model_alias(name):
    name = name.lower().removeprefix("docker.io/")
    return name if ":" in name else name + ":latest"

def combined_profile(original, context, keys):
    cfg = original
    for key in keys:
        cfg = profile(cfg, context, key)
    # Qwen3.6 is primary when both are selected; a single selected model is primary.
    primary = "qwen36" if "qwen36" in keys else keys[0]
    cfg["model"]["name"] = "docker.io/" + MODELS[primary][0]
    return cfg

def harden_qwen_config(cfg):
    """Strengthen user-level execution approvals, not corporate policy."""
    result = copy.deepcopy(cfg)
    tools_cfg = obj(result, "tools")
    # Keep stricter plan mode if explicitly chosen.
    if tools_cfg.get("approvalMode") != "plan":
        tools_cfg["approvalMode"] = "default"
    return result

def harden_junie_config(cfg, keys):
    """Merge documented user defaults without touching audit or integrations."""
    result = copy.deepcopy(cfg)
    primary = "qwen36" if "qwen36" in keys else keys[0]
    result["model"] = "custom:" + primary + "-local"
    result["brave"] = False
    return result

def config_matches(rows, model, context, flags):
    """True: exact stored config; False: known mismatch; None: unknown format."""
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        return None
    matches = []
    for row in rows:
        name = row.get("Model")
        if not isinstance(name, str) or not isinstance(row.get("Config"), dict):
            return None
        if model_alias(name) == model_alias(model) and row.get("Mode") == "completion":
            matches.append(row)
    if not matches:
        return False
    if len(matches) != 1:
        return None
    row = matches[0]
    config = row["Config"]
    if str(row.get("Backend", "")).lower() != "llama.cpp":
        return False
    # Compare complete flag list, not just presence, to catch conflicting flags.
    return config.get("context-size") == context and config.get("runtime-flags") == flags

def stored_config(model, context, flags):
    result = docker("configure", "show", model, check=False)
    if result.returncode == 0:
        try:
            return config_matches(json.loads(result.stdout), model, context, flags)
        except ValueError:
            pass
    # Older clients may lack 'configure show' even when the daemon has GET support.
    # This GET is read-only. Never assume a cached receipt is the live configuration.
    try:
        rows = api("/_configure?" + urllib.parse.urlencode({"model": model}),
                   base="http://127.0.0.1:12434/engines")
        return config_matches(rows, model, context, flags)
    except (OSError, ValueError):
        return None

def parse_ps_json(rows):
    # Docker's Go API may encode an empty slice as null.
    if rows is None:
        return []
    if not isinstance(rows, list):
        raise ValueError("Unexpected running-model API response")
    names = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Unexpected running-model API entry")
        name = row.get("model_name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Missing model name in running-model API")
        names.append(name.strip())
    return names

def parse_ps_table(output):
    """Recognize known CLI output; fail closed on unknown nonempty rows."""
    names = []
    for line in output.splitlines():
        line = re.sub(r"\x1b\[[0-9;]*m", "", line).strip()
        if not line:
            continue
        if re.fullmatch(r"[+\-|=:\s┌┐└┘├┤┬┴┼─│]+", line):
            continue
        line = line.strip("|│ ").strip()
        normalized = " ".join(line.upper().replace("|", " ").replace("│", " ").split())
        if re.fullmatch(r"NO (?:RUNNING MODELS|MODELS (?:ARE )?RUNNING|ACTIVE MODELS)\.?", normalized):
            continue
        if re.match(r"^(?:MODEL NAME|MODEL|NAME)\s+(?:BACKEND|MODE|STATUS|ID|SIZE|CONTEXT|UNTIL|LAST USED)\b", normalized):
            continue
        name = re.split(r"[\s|│]+", line)[0]
        if "/" not in name and not re.fullmatch(r"(?:sha256:)?[0-9a-f]{12,64}", name):
            raise RuntimeError("Unrecognized docker model ps output; inspect manually")
        names.append(name)
    return names

def loaded_models():
    # Use the same structured /engines/ps API as the upstream Docker CLI.
    # Older Desktop versions may not expose it through host TCP.
    try:
        rows = api("/ps", base="http://127.0.0.1:12434/engines")
        return parse_ps_json(rows)
    except (OSError, ValueError):
        return parse_ps_table(docker("ps").stdout)

def unload(model):
    names = loaded_models()
    if not any(model_alias(name) == model_alias(model) for name in names):
        return
    docker("unload", model)
    if any(model_alias(name) == model_alias(model) for name in loaded_models()):
        raise RuntimeError(f"{model} still loaded after unload")
    report(model, "UNLOADED")

def runtime_flags(q8_cache=False, mtp=False, draft_tokens=2):
    if not 1 <= draft_tokens <= 6:
        raise ValueError("MTP draft tokens must be in 1..6")
    flags = ["--parallel", "1"]
    if q8_cache or mtp:
        flags += ["--flash-attn", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
    if mtp:
        flags += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(draft_tokens)]
    return flags

def selected_keys(model, mtp=False):
    keys = list(STANDARD_KEYS) if model == "both" else [model]
    return [MTP_KEYS[key] for key in keys] if mtp else keys

def mtp_stats(logs):
    # Only MTP-specific statistics count; generic draft or ngram stats do not.
    return [(int(generated), int(accepted)) for generated, accepted in re.findall(
        r"statistics\s+draft[-_]mtp:[^\n]*?#gen tokens\s*=\s*(\d+),\s*#acc tokens\s*=\s*(\d+)",
        logs, re.I)]

def fresh_mtp_stats(before, after):
    prior, current = mtp_stats(before), mtp_stats(after)
    if len(current) <= len(prior) or current[:len(prior)] != prior:
        raise RuntimeError("Fresh MTP statistics unavailable; inspect runner logs and MTP weights")
    generated, accepted = current[-1]
    if not 0 < accepted <= generated:
        raise RuntimeError("MTP produced no accepted draft tokens; check compatibility")
    return generated, accepted

def fresh_decode_rate(before, after):
    pattern = r"(?m)^[^\n]*?(?<!prompt )\beval time\s*=[^\n]*?([\d.]+)\s+tokens per second\)"
    # The negative lookbehind excludes the prompt eval line.
    prior, current = re.findall(pattern, before), re.findall(pattern, after)
    return float(current[-1]) if len(current) > len(prior) and current[:len(prior)] == prior else None

def smoke_test(model, context, mtp=False):
    before = docker("logs", timeout=60)
    pattern = r"n_slots\s*=\s*(\d+).*?n_ctx_slot\s*=\s*(\d+)"
    before_logs = before.stdout + before.stderr
    prior = re.findall(pattern, before_logs)
    started = datetime.datetime.now()
    response = api("/chat/completions", {
        "model": "docker.io/" + model,
        "messages": [{"role": "user", "content": "Write a Java class with five simple pure methods and JUnit 5 tests. Output code only; no tools."}],
        "max_tokens": 512, "stream": False}, timeout=600)
    choices = response.get("choices", [])
    if not choices or not isinstance(choices[0].get("message"), dict):
        raise RuntimeError("Unexpected completion response")
    message = choices[0]["message"]
    if not (message.get("content") or message.get("reasoning_content")):
        raise RuntimeError("Empty completion")
    after = docker("logs", timeout=60)
    after_logs = after.stdout + after.stderr
    actual = re.findall(pattern, after_logs)
    names = loaded_models()
    if not names or any(model_alias(n) != model_alias(model) for n in names):
        raise RuntimeError("Cannot attribute runtime confirmation to the selected model")
    if len(actual) <= len(prior) or actual[:len(prior)] != prior or actual[-1] != ("1", str(context)):
        raise RuntimeError("Fresh n_slots=1 / n_ctx_slot confirmation not found; inspect runner logs")
    if mtp:
        generated, accepted = fresh_mtp_stats(before_logs, after_logs)
        report(model + " MTP", "VERIFIED", f"{accepted}/{generated} draft tokens accepted ({accepted / generated:.1%})")
    rate = fresh_decode_rate(before_logs, after_logs)
    report(model + " decode rate", "MEASURED" if rate is not None else "UNVERIFIED",
           f"{rate:.2f} tokens/s (synthetic smoke prompt)" if rate is not None else "timing unavailable")
    report(model, "PASSED", f"short inference; slots=1, context={context}; "
           f"{(datetime.datetime.now()-started).total_seconds():.1f}s")

def mtp_self_test():
    assert DEFAULT_CONTEXT == 98304
    assert selected_keys("both") == ["qwen36", "qwen38"]
    assert selected_keys("both", True) == ["qwen36-mtp", "qwen38-mtp"]
    assert selected_keys("qwen38", True) == ["qwen38-mtp"]
    assert runtime_flags() == ["--parallel", "1"]
    flags = runtime_flags(mtp=True)
    assert flags == ["--parallel", "1", "--flash-attn", "on", "--cache-type-k", "q8_0",
                     "--cache-type-v", "q8_0", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]
    assert runtime_flags(mtp=True, draft_tokens=6)[-1] == "6"
    for invalid in (0, 7):
        try:
            runtime_flags(mtp=True, draft_tokens=invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid draft length accepted")
    keys = selected_keys("both", True)
    cfg = combined_profile({}, DEFAULT_CONTEXT, keys)
    assert combined_profile(cfg, DEFAULT_CONTEXT, keys) == cfg
    for key in keys:
        model = MODELS[key][0]
        assert junie_profile(DEFAULT_CONTEXT, key)["maxContextLength"] == 98304
        assert junie_profile(DEFAULT_CONTEXT, key)["id"] == "docker.io/" + model
        assert any(e["id"] == "docker.io/" + model and
                   e["generationConfig"]["contextWindowSize"] == 98304
                   for e in cfg["modelProviders"]["openai"])
    baseline = combined_profile(cfg, DEFAULT_CONTEXT, selected_keys("both"))
    assert baseline["model"]["name"] == MODEL_ID
    assert len(baseline["modelProviders"]["openai"]) == 4
    old = "statistics draft-mtp: #gen tokens = 4, #acc tokens = 3\n"
    new = "statistics  draft-mtp: #calls(b,g,a) = 1 152 152, #gen drafts = 152, #acc drafts = 125, #gen tokens = 304, #acc tokens = 237\n"
    assert fresh_mtp_stats(old, old + new) == (304, 237)
    for invalid in (old, new, old + "statistics ngram: #gen tokens = 5, #acc tokens = 4\n",
                    old + "statistics draft-mtp: #gen tokens = 5, #acc tokens = 0\n"):
        try:
            fresh_mtp_stats(old, invalid)
        except RuntimeError:
            pass
        else:
            raise AssertionError("Missing or stale MTP evidence accepted")
    timing = "prompt eval time = 25.0 ms / 4 tokens (6.25 ms per token, 160.00 tokens per second)\n"
    timing += "        eval time = 100.0 ms / 2 tokens (50.0 ms per token, 20.00 tokens per second)\n"
    assert fresh_decode_rate("", timing) == 20.0
    assert fresh_decode_rate(timing, timing) is None
    assert fresh_decode_rate("", timing.splitlines()[0]) is None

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
    both = combined_profile(original, DEFAULT_CONTEXT, list(STANDARD_KEYS))
    assert both["model"]["name"] == MODEL_ID
    assert combined_profile(both, DEFAULT_CONTEXT, list(STANDARD_KEYS)) == both
    for key in STANDARD_KEYS:
        model = MODELS[key][0]
        j = junie_profile(DEFAULT_CONTEXT, key)
        assert j["id"] == "docker.io/" + model and j["maxContextLength"] == DEFAULT_CONTEXT
        matches = [e for e in both["modelProviders"]["openai"] if e["id"] == j["id"]]
        assert len(matches) == 1
        assert matches[0]["generationConfig"]["contextWindowSize"] == DEFAULT_CONTEXT
    sample = [{"Model": MODEL, "Backend": "llama.cpp", "Mode": "completion",
               "Config": {"context-size": DEFAULT_CONTEXT, "runtime-flags": ["--parallel", "1"]}}]
    assert config_matches(sample, MODEL, DEFAULT_CONTEXT, ["--parallel", "1"]) is True
    assert config_matches(sample, MODEL, 65536, ["--parallel", "1"]) is False
    assert config_matches(sample, MODEL, DEFAULT_CONTEXT, ["--parallel", "2"]) is False
    assert config_matches({}, MODEL, DEFAULT_CONTEXT, []) is None
    assert config_matches([], MODEL, DEFAULT_CONTEXT, []) is False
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
    assert parse_ps_json(None) == []
    assert parse_ps_json([]) == []
    assert parse_ps_json([{"model_name": MODEL, "backend_name": "llama.cpp"}]) == [MODEL]
    try:
        parse_ps_json([{"backend_name": "llama.cpp"}])
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid running-model API entry was accepted")
    assert parse_ps_table("") == []
    assert parse_ps_table("No models running.\n") == []
    assert parse_ps_table("No running models\n") == []
    assert parse_ps_table("MODEL NAME  BACKEND  MODE  UNTIL\n") == []
    assert parse_ps_table("MODEL  BACKEND  MODE  UNTIL\n" + MODEL + "  llama.cpp completion 5m\n") == [MODEL]
    assert parse_ps_table("| MODEL NAME | BACKEND | MODE |\n| " + MODEL + " | llama.cpp | completion |\n") == [MODEL]
    try:
        parse_ps_table("unexpected error\n")
    except RuntimeError:
        pass
    else:
        raise AssertionError("Unknown ps output was accepted")
    # Installer and CLI status tests use mocks: never download or run real tools.
    from unittest.mock import patch
    module = sys.modules[__name__]
    version = subprocess.CompletedProcess(["qwen", "--version"], 0, "0.29.1", "")
    with patch.object(module, "find_qwen", return_value="/test/qwen"), \
         patch.object(module, "run", return_value=version), \
         patch.object(subprocess, "run") as installer:
        assert ensure_qwen() == "/test/qwen"
        assert not installer.called
        assert report_qwen_status("/test/qwen") is True
    with patch.object(module, "find_qwen", side_effect=[None, "/test/qwen"]), \
         patch.object(module, "run", return_value=version), \
         patch.object(subprocess, "run") as installer:
        assert ensure_qwen() == "/test/qwen"
        assert installer.call_count == 2
        assert installer.call_args_list[0].args[0][-1] == QWEN_INSTALLER
        assert installer.call_args_list[1].args[0][-2:] == ["--method", "standalone"]
    assert report_qwen_status(None) is False
    with patch.object(module, "run", side_effect=subprocess.TimeoutExpired("qwen", 60)):
        assert report_qwen_status("/test/qwen") is False
    for key in MODELS:
        command = shlex.split(qwen_launch_command("/path with spaces/qwen", key))
        assert command == ["DMR_API_KEY=not-needed", "/path with spaces/qwen",
                           "--auth-type", "openai", "--model", "docker.io/" + MODELS[key][0]]
    assert QWEN_COMPACTION_THRESHOLD == 0.50
    assert QWEN_OUTPUT_TOKENS == 8192
    assert both["context"]["autoCompactThreshold"] == QWEN_COMPACTION_THRESHOLD
    for key in STANDARD_KEYS:
        entry = next(e for e in both["modelProviders"]["openai"]
                     if e.get("id") == "docker.io/" + MODELS[key][0])
        assert entry["generationConfig"]["samplingParams"]["max_tokens"] == QWEN_OUTPUT_TOKENS
    print("Configuration, parser, installer-mock and temporary-file self-tests passed (no downloads, Docker or user settings writes).")

# Static privacy review only. Never change monitoring or security controls.
PRIVACY_FIELDS = (
    ("privacy", "usageStatisticsEnabled"),
    ("telemetry", "enabled"),
    ("telemetry", "logPrompts"),
    ("telemetry", "includeSensitiveSpanAttributes"),
    ("model", "enableOpenAILogging"),
)

def field_state(cfg, section, key):
    value = cfg.get(section)
    if value is None:
        return "UNVERIFIED"
    if not isinstance(value, dict):
        return "UNVERIFIED"
    value = value.get(key)
    if value is False:
        return "CONFIGURED OFF"
    if value is True:
        return "CONFIGURED ON"
    return "UNVERIFIED"

def local_endpoint(value, expected):
    # Strict equality: no redirects, credentials, query strings, or alternate hosts.
    return isinstance(value, str) and value == expected

def qwen_security_findings(cfg, keys):
    rows = [("Qwen Code " + ".".join((section, key)),
             field_state(cfg, section, key))
            for section, key in PRIVACY_FIELDS]
    providers = cfg.get("modelProviders")
    entries = providers.get("openai") if isinstance(providers, dict) else None
    for key in keys:
        model = MODELS[key][0]
        matches = [entry for entry in entries
                   if isinstance(entry, dict) and entry.get("id") == "docker.io/" + model
                   ] if isinstance(entries, list) else []
        valid = len(matches) == 1 and local_endpoint(matches[0].get("baseUrl"), BASE)
        rows.append((key + " Qwen Code endpoint",
                     "LOCAL CONFIGURED" if valid else "REVIEW REQUIRED"))
    # Other model routes are preserved, not silently deleted. Flag them.
    local_ids = {"docker.io/" + model for model, _ in MODELS.values()}
    additional = not isinstance(providers, dict)
    if isinstance(providers, dict):
        for provider, routes in providers.items():
            if not isinstance(routes, list):
                additional = True
                continue
            if any(not isinstance(route, dict) or provider != "openai"
                   or not isinstance(route.get("id"), str) or route.get("id") not in local_ids
                   or not local_endpoint(route.get("baseUrl"), BASE)
                   for route in routes):
                additional = True
    rows.append(("Qwen Code additional stored model routes",
                 "REVIEW REQUIRED" if additional else "NO ADDITIONAL DECLARATIONS"))
    model_cfg = cfg.get("model")
    selected = model_cfg.get("name") if isinstance(model_cfg, dict) else None
    persisted_url = model_cfg.get("baseUrl") if isinstance(model_cfg, dict) else None
    rows.append(("Qwen Code stored selected model",
                 "LOCAL CONFIGURED" if isinstance(selected, str) and selected in local_ids
                 and (persisted_url is None or local_endpoint(persisted_url, BASE))
                 else "REVIEW REQUIRED"))
    mcp = cfg.get("mcpServers")
    rows.append(("Qwen Code user MCP configuration",
                 "NONE DECLARED" if mcp == {} else
                 "REVIEW REQUIRED" if isinstance(mcp, dict) else "UNVERIFIED"))
    tools_cfg = cfg.get("tools")
    approval = tools_cfg.get("approvalMode") if isinstance(tools_cfg, dict) else None
    rows.append(("Qwen Code stored approval mode",
                 "CONFIRMATION CONFIGURED" if approval == "default" or approval == "plan"
                 else "UNVERIFIED" if approval is None else "REVIEW REQUIRED"))
    rows.append(("Qwen Code effective tool permissions", "UNVERIFIED"))
    return rows

def junie_security_findings(cfg, key):
    valid = (local_endpoint(cfg.get("baseUrl"), BASE + "/chat/completions")
             and cfg.get("id") == "docker.io/" + MODELS[key][0]
             and cfg.get("apiType") == "OpenAICompletion"
             and not any(name in cfg for name in ("primaryModel", "fasterModel")))
    return [(key + " Junie endpoint", "LOCAL CONFIGURED" if valid else "REVIEW REQUIRED")]

def junie_user_security_findings(cfg):
    selection = cfg.get("model")
    local_choices = {"custom:" + key + "-local" for key in MODELS}
    return [
        ("Junie stored default model", "LOCAL CONFIGURED"
         if isinstance(selection, str) and selection in local_choices else "REVIEW REQUIRED"),
        ("Junie stored brave mode", "CONFIRMATION CONFIGURED"
         if cfg.get("brave") is False else "UNVERIFIED"
         if "brave" not in cfg else "REVIEW REQUIRED"),
        ("Junie additional provider or proxy declarations", "REVIEW REQUIRED"
         if any(cfg.get(name) for name in ("provider", "byok", "proxies", "model-locations"))
         else "NO ADDITIONAL DECLARATIONS"),
        ("Junie built-in helper routes / effective permissions", "UNVERIFIED"),
    ]

def security_check(keys, agent):
    # Only read selected local profile files; no CLI launches, network calls,
    # credential stores, session logs, repository sources or settings writes.
    rows = []
    def inspect(path, label, check):
        try:
            raw, cfg = read_settings(path)
            if raw is None:
                rows.append((label, "MISSING"))
            else:
                rows.extend(check(cfg))
        except (OSError, ValueError, RuntimeError):
            # Do not expose paths, raw configuration or exception contents.
            rows.append((label, "UNVERIFIED"))

    if agent in ("both", "qwen"):
        inspect(SETTINGS, "Qwen Code user settings",
                lambda cfg: qwen_security_findings(cfg, keys))
    if agent in ("both", "junie"):
        for key in keys:
            inspect(junie_path(key), key + " Junie profile",
                    lambda cfg, key=key: junie_security_findings(cfg, key))
        inspect(JUNIE_USER_CONFIG, "Junie user config", junie_user_security_findings)
        rows.append(("Junie effective statistics sharing", "UNVERIFIED"))
        rows.append(("Junie MCP and approval policy", "UNVERIFIED"))
    rows.extend([
        ("Effective settings / project and managed overrides", "UNVERIFIED"),
        ("Agent extensions and automatic updates", "REVIEW REQUIRED"),
        ("Docker Desktop analytics policy", "UNVERIFIED"),
        ("Session logs and sensitive-data retention", "UNVERIFIED"),
        ("Network egress / MCP allowlist / sandbox enforcement", "UNVERIFIED"),
        ("Corporate authorization / audit / EDR / DLP", "UNVERIFIED"),
    ])
    for label, state in rows:
        report(label, state)
    report("Security assessment", "REVIEW REQUIRED",
           "Static observations only; no policy compliance or zero-egress guarantee. "
           "Obtain security-team approval before processing confidential code.")
    return 2

def security_self_test():
    sample = combined_profile({}, DEFAULT_CONTEXT, list(STANDARD_KEYS))
    sample["privacy"] = {"usageStatisticsEnabled": False}
    sample["telemetry"] = {"enabled": True, "logPrompts": "false"}
    sample["mcpServers"] = {}
    rows = dict(qwen_security_findings(sample, list(STANDARD_KEYS)))
    assert rows["Qwen Code privacy.usageStatisticsEnabled"] == "CONFIGURED OFF"
    assert rows["Qwen Code telemetry.enabled"] == "CONFIGURED ON"
    assert rows["Qwen Code telemetry.logPrompts"] == "UNVERIFIED"
    assert rows["Qwen Code telemetry.includeSensitiveSpanAttributes"] == "UNVERIFIED"
    assert rows["qwen36 Qwen Code endpoint"] == "LOCAL CONFIGURED"
    assert rows["qwen38 Qwen Code endpoint"] == "LOCAL CONFIGURED"
    assert rows["Qwen Code user MCP configuration"] == "NONE DECLARED"
    sample["modelProviders"]["openai"][0]["baseUrl"] = BASE + "?secret=not-for-output"
    rows = dict(qwen_security_findings(sample, ["qwen36"]))
    assert rows["qwen36 Qwen Code endpoint"] == "REVIEW REQUIRED"
    assert "secret" not in repr(rows)
    assert field_state({"privacy": []}, "privacy", "usageStatisticsEnabled") == "UNVERIFIED"
    for key in MODELS:
        profile = junie_profile(DEFAULT_CONTEXT, key)
        assert junie_security_findings(profile, key)[0][1] == "LOCAL CONFIGURED"
        profile["fasterModel"] = {}
        assert junie_security_findings(profile, key)[0][1] == "REVIEW REQUIRED"
    original = {"telemetry": {"enabled": True}, "privacy": {"usageStatisticsEnabled": True},
                "tools": {"approvalMode": "yolo", "exclude": ["run_shell_command"]},
                "mcpServers": {"approved": {"command": "approved-tool"}}}
    hardened = harden_qwen_config(original)
    assert hardened["tools"]["approvalMode"] == "default"
    assert hardened["tools"]["exclude"] == original["tools"]["exclude"]
    for field in ("telemetry", "privacy", "mcpServers"):
        assert hardened[field] == original[field]
    assert original["tools"]["approvalMode"] == "yolo"
    assert harden_qwen_config(hardened) == hardened
    assert harden_qwen_config({"tools": {"approvalMode": "plan"}})["tools"]["approvalMode"] == "plan"
    j_original = {"brave": True, "auto-update": True, "hooks": {"sentinel": []},
                  "mcp-locations": ["approved"], "provider": "approved"}
    j = harden_junie_config(j_original, list(STANDARD_KEYS))
    assert j["brave"] is False and j["model"] == "custom:qwen36-local"
    assert harden_junie_config(j, list(STANDARD_KEYS)) == j
    for field in ("auto-update", "hooks", "mcp-locations", "provider"):
        assert j[field] == j_original[field]
    assert harden_junie_config({}, ["qwen38"])["model"] == "custom:qwen38-local"
    assert dict(junie_user_security_findings(j))["Junie stored brave mode"] == "CONFIRMATION CONFIGURED"
    extra = combined_profile({}, DEFAULT_CONTEXT, list(STANDARD_KEYS))
    assert dict(qwen_security_findings(extra, list(STANDARD_KEYS)))["Qwen Code additional stored model routes"] == "NO ADDITIONAL DECLARATIONS"
    extra["modelProviders"]["openai"].append({"id": [], "baseUrl": BASE})
    assert dict(qwen_security_findings(extra, list(STANDARD_KEYS)))["Qwen Code additional stored model routes"] == "REVIEW REQUIRED"
    extra["modelProviders"]["openai"].pop()
    extra["modelProviders"]["anthropic"] = [{"id": "test-external"}]
    assert dict(qwen_security_findings(extra, list(STANDARD_KEYS)))["Qwen Code additional stored model routes"] == "REVIEW REQUIRED"


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_gguf(path, expected):
    if not path.is_file() or path.is_symlink():
        raise RuntimeError("GGUF must be an existing regular file, not a symlink")
    with path.open("rb") as stream:
        if stream.read(4) != b"GGUF":
            raise RuntimeError("Invalid GGUF magic")
    if not re.fullmatch(r"[a-fA-F0-9]{64}", expected or ""):
        raise RuntimeError("A trusted SHA-256 is required")
    if file_sha256(path) != expected.lower():
        raise RuntimeError("GGUF SHA-256 mismatch; do not package this file")
    report("GGUF integrity", "PASSED", "SHA-256 matches")


def provision_mtp38(args):
    # The caller already checked that the target model is absent. Never overwrite it.
    if args.mtp_gguf:
        path = Path(args.mtp_gguf).expanduser().absolute()
        verify_gguf(path, args.mtp_sha256 or MTP38_SHA256)
    else:
        if not args.allow_community_model:
            raise RuntimeError("Qwen3.8 MTP requires explicit approval of the pinned community GGUF: "
                               "rerun --install --enable-mtp --model qwen38 --allow-community-model, "
                               "or supply --mtp-gguf and --mtp-sha256. See README.")
        MTP38_CACHE.mkdir(mode=0o700, parents=True, exist_ok=True)
        if MTP38_CACHE.is_symlink():
            raise RuntimeError("Refusing symlinked model cache")
        path = MTP38_CACHE / "Qwen3.8-27B-Q4_K_M.gguf"
        partial = path.with_suffix(".gguf.part")
        if not path.exists():
            if partial.is_symlink():
                raise RuntimeError("Refusing symlinked partial download")
            # Leave space for the download, Docker's copy and working storage.
            if shutil.disk_usage(MTP38_CACHE).free + (partial.stat().st_size if partial.exists() else 0) < 40 * 1024**3:
                raise RuntimeError("Need at least 40 GiB free for new Qwen3.8 MTP download and packaging")
            report("Qwen3.8 GGUF", "DOWNLOADING", "pinned community artifact; resumable")
            subprocess.run(["curl", "--fail", "--show-error", "--location",
                            "--proto", "=https", "--proto-redir", "=https",
                            "--connect-timeout", "20", "--speed-time", "120",
                            "--speed-limit", "1024", "--max-time", "14400",
                            "--continue-at", "-", "--output", str(partial), MTP38_URL],
                           check=True, timeout=14500)
            verify_gguf(partial, MTP38_SHA256)
            os.replace(partial, path)
        else:
            verify_gguf(path, MTP38_SHA256)
            report("GGUF download", "PASSED", "verified cached file")
    if model_alias(LOCAL_MTP_MODEL) in {model_alias(m["id"]) for m in api("/models")["data"]}:
        report(LOCAL_MTP_MODEL, "PASSED", "already registered; runtime verification follows")
        return
    if shutil.disk_usage(Path.home()).free < path.stat().st_size + 2 * 1024**3:
        raise RuntimeError("Insufficient free space for Docker model packaging")
    docker("package", "--gguf", str(path), LOCAL_MTP_MODEL, timeout=3600)
    if model_alias(LOCAL_MTP_MODEL) not in {model_alias(m["id"]) for m in api("/models")["data"]}:
        raise RuntimeError("Packaged model not visible in Docker Model Runner")
    report(LOCAL_MTP_MODEL, "INSTALLED", "Docker model package")


def ensure_desktop():
    """Only enable an authorized local Docker Desktop; no sudo or policy changes."""
    if not shutil.which("docker"):
        for directory in (Path.home() / ".docker" / "bin", Path("/usr/local/bin"),
                          Path("/Applications/Docker.app/Contents/Resources/bin")):
            if (directory / "docker").is_file():
                os.environ["PATH"] = str(directory) + os.pathsep + os.environ.get("PATH", "")
                break
    if not shutil.which("docker"):
        raise RuntimeError("Install Docker Desktop for Apple Silicon from docker.com and accept its license; "
                           "then rerun bootstrap.sh")
    # Never contact a remote Docker context while bootstrapping.
    current = run("docker", "context", "show", check=False)
    if current.returncode or current.stdout.strip() != "desktop-linux":
        run("open", "-a", "Docker", timeout=30)
        raise RuntimeError("Complete Docker Desktop onboarding, select desktop-linux, and retry")
    result = run("docker", "info", check=False, timeout=30)
    if result.returncode:
        run("open", "-a", "Docker", timeout=30)
        for _ in range(24):
            time.sleep(5)
            if run("docker", "info", check=False, timeout=30).returncode == 0:
                break
        else:
            raise RuntimeError("Docker Desktop did not become ready; complete its onboarding and retry")
    if run("docker", "context", "show").stdout.strip() != "desktop-linux":
        raise RuntimeError("Select the authorized local desktop-linux context and retry")
    status = docker("status", check=False)
    try:
        ready = bool(re.search(r"llama\\.cpp\\s+Running", status.stdout, re.I)) and isinstance(api("/models").get("data"), list)
    except (OSError, ValueError, AttributeError):
        ready = False
    if ready:
        report("Docker Model Runner / host API", "PASSED", "already ready")
        return
    run("docker", "desktop", "enable", "model-runner", "--tcp", "12434", timeout=180)
    for _ in range(24):
        try:
            status = docker("status", check=False)
            if re.search(r"llama\\.cpp\\s+Running", status.stdout, re.I) and isinstance(api("/models").get("data"), list):
                report("Docker Model Runner / host API", "CONFIGURED")
                return
        except (OSError, ValueError, AttributeError):
            pass
        time.sleep(5)
    raise RuntimeError("Model Runner not ready; inspect Docker Desktop settings and authorized port 12434")


def acquire_setup_lock():
    # Advisory lock, released by the OS even on process termination.
    path = Path.home() / ".qwen-optimization-m4.lock"
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        raise RuntimeError("Another setup process is running")
    return fd



def provisioning_self_test():
    from unittest.mock import patch
    from types import SimpleNamespace
    assert model_alias("docker.io/" + LOCAL_MTP_MODEL) == model_alias(LOCAL_MTP_MODEL)
    assert re.fullmatch(r"[a-f0-9]{64}", MTP38_SHA256)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "model.gguf"
        path.write_bytes(b"GGUFsynthetic")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        verify_gguf(path, digest)
        for expected in ("invalid", "0" * 64):
            try:
                verify_gguf(path, expected)
            except RuntimeError:
                pass
            else:
                raise AssertionError("Invalid checksum accepted")
        invalid = Path(directory) / "invalid.gguf"
        invalid.write_bytes(b"wrong magic")
        try:
            verify_gguf(invalid, hashlib.sha256(invalid.read_bytes()).hexdigest())
        except RuntimeError:
            pass
        else:
            raise AssertionError("Invalid GGUF magic accepted")
        args = SimpleNamespace(mtp_gguf=str(path), mtp_sha256=digest, allow_community_model=False)
        found = {"data": [{"id": "docker.io/" + LOCAL_MTP_MODEL}]}
        with patch(__name__ + ".api", return_value=found), patch(__name__ + ".docker") as command:
            provision_mtp38(args)
            command.assert_not_called()
        with patch(__name__ + ".api", side_effect=[{"data": []}, found]), \
             patch(__name__ + ".docker") as command, \
             patch("shutil.disk_usage", return_value=SimpleNamespace(free=50 * 1024**3)):
            provision_mtp38(args)
            command.assert_called_once_with("package", "--gguf", str(path), LOCAL_MTP_MODEL, timeout=3600)
        denied = SimpleNamespace(mtp_gguf=None, mtp_sha256=None, allow_community_model=False)
        with patch(__name__ + ".docker") as command:
            try:
                provision_mtp38(denied)
            except RuntimeError:
                pass
            else:
                raise AssertionError("Unapproved community download permitted")
            command.assert_not_called()
    print("MTP provisioning self-tests passed (no downloads or Docker calls).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true", help="apply after closing all agent sessions")
    mode.add_argument("--self-test", action="store_true", help="test configuration and temporary files")
    mode.add_argument("--install", action="store_true", help="install selected agent CLIs and models if missing")
    mode.add_argument("--check", action="store_true", help="read-only diagnostics; nonzero if not fully configured")
    mode.add_argument("--security-check", action="store_true", help="read-only static privacy review; exit 2 pending security approval")
    parser.add_argument("--context", type=int, choices=[32768, 49152, 65536, 98304],
                        default=DEFAULT_CONTEXT)
    parser.add_argument("--model", choices=["both", "qwen36", "qwen38"], default="both")
    parser.add_argument("--pull", action="store_true", help="download missing selected models")
    parser.add_argument("--agent", choices=["both", "junie", "qwen"], default="both")
    parser.add_argument("--q8-cache", action="store_true", help="experimental quantized K/V cache")
    parser.add_argument("--enable-mtp", action="store_true",
                        help="experimental MTP profiles; 96K default retained; implies Q8 KV cache and Flash Attention")
    parser.add_argument("--mtp-draft-tokens", type=int, choices=range(1, 7), default=None,
                        help="maximum draft tokens, 1..6 (default 2; requires --enable-mtp)")
    parser.add_argument("--allow-community-model", action="store_true", help="approve pinned Bartowski Qwen3.8 MTP GGUF download")
    parser.add_argument("--mtp-gguf", help="use a reviewed local Qwen3.8 embedded-MTP GGUF")
    parser.add_argument("--mtp-sha256", help="trusted SHA-256 of local GGUF; defaults to pinned artifact hash")
    parser.add_argument("--bootstrap", action="store_true", help="start local Docker Desktop and enable Model Runner if necessary; requires --install")
    parser.add_argument("--verify", action="store_true", help="repeat short inference even if configured")
    parser.add_argument("--harden", action="store_true", help="merge safer local model and approval defaults; requires --apply, --install or --check")
    args = parser.parse_args()
    if args.bootstrap and not args.install:
        parser.error("--bootstrap requires --install")
    if (args.allow_community_model or args.mtp_gguf or args.mtp_sha256) and not (args.enable_mtp and args.model in ("qwen38", "both") and (args.install or (args.apply and args.pull))):
        parser.error("GGUF acquisition options require Qwen3.8 MTP and --install or --apply --pull")
    if args.mtp_sha256 and not args.mtp_gguf:
        parser.error("--mtp-sha256 requires --mtp-gguf")
    if args.mtp_draft_tokens is not None and not args.enable_mtp:
        parser.error("--mtp-draft-tokens requires --enable-mtp")
    if args.enable_mtp and args.context != DEFAULT_CONTEXT:
        parser.error("MTP profiles require the 96K (98304 tokens) context")
    if args.harden and not (args.apply or args.install or args.check):
        parser.error("--harden requires --apply, --install or --check")
    if args.self_test:
        self_test()
        mtp_self_test()
        provisioning_self_test()
        security_self_test()
        print("Static security-review self-tests passed.")
        return
    if args.security_check:
        if args.pull or args.verify or args.q8_cache:
            parser.error("--security-check cannot download, run inference or configure cache")
        keys = selected_keys(args.model, args.enable_mtp)
        return security_check(keys, args.agent)
    if args.check and (args.pull or args.verify):
        parser.error("--check cannot download or run inference")
    keys = selected_keys(args.model, args.enable_mtp)
    selected = [MODELS[key][0] for key in keys]
    configure_junie = args.agent in ("both", "junie")
    configure_qwen = args.agent in ("both", "qwen")
    flags = runtime_flags(args.q8_cache, args.enable_mtp, args.mtp_draft_tokens or 2)
    if args.enable_mtp:
        report("MTP", "EXPERIMENTAL", "96K, one slot; actual draft acceptance must be verified")
        if LOCAL_MTP_MODEL in selected:
            report(LOCAL_MTP_MODEL, "EXPERIMENTAL", "pinned GGUF packaged by Docker; existing model reused")
    for model in selected:
        print("docker model configure --context-size", args.context, model, "--", " ".join(flags))
    if not (args.apply or args.install or args.check):
        print("Dry run: no changes. Use --check, --security-check, --install or --apply.")
        return
    if sys.version_info < (3, 9):
        raise RuntimeError("Python 3.9 or newer required")
    report("Python", "VERIFIED", platform.python_version())
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("Run on Apple Silicon macOS")
    if os.geteuid() == 0:
        raise RuntimeError("Run as your regular user, without sudo")
    report("Apple Silicon", "VERIFIED")
    if args.apply or args.install:
        lock_fd = acquire_setup_lock()
    for key in ("DOCKER_HOST", "DOCKER_CONTEXT", "MODEL_RUNNER_HOST", "MODEL_RUNNER_CONTEXT"):
        if os.environ.get(key):
            raise RuntimeError(f"Unset {key} only after verifying you are using local Docker Desktop")
    if args.bootstrap:
        ensure_desktop()
    if not shutil.which("docker"):
        raise RuntimeError("Install and start Docker Desktop with Model Runner enabled")
    if run("docker", "context", "show").stdout.strip() != "desktop-linux":
        raise RuntimeError("Use the authorized local Docker Desktop context")
    report("Docker CLI / desktop-linux context", "VERIFIED")
    memory = int(run("sysctl", "-n", "hw.memsize").stdout.strip())
    report("Physical memory", "VERIFIED", f"{memory / 1024**3:.0f} GiB")
    if memory < 32 * 1024**3 and args.context == DEFAULT_CONTEXT:
        raise RuntimeError("96K profile targets a 32 GiB or larger Mac")
    if args.context == DEFAULT_CONTEXT:
        report("96K on 32 GiB", "WARNING", "experimental, especially dense Qwen3.8")
    status = docker("status").stdout
    if not re.search(r"llama\.cpp\s+Running", status, re.I):
        raise RuntimeError("Native llama.cpp runner not reported running; inspect docker model status")
    report("Docker Model Runner / llama.cpp", "RUNNING")
    try:
        model_ids = {model_alias(m["id"]) for m in api("/models")["data"]}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError("Verify authorized local Model Runner TCP support on port 12434") from exc

    profiles = []
    if configure_qwen:
        raw, original = read_settings()
        desired = combined_profile(original, args.context, keys)
        if args.harden:
            desired = harden_qwen_config(desired)
        profiles.append((SETTINGS, raw, original, desired))
    if configure_junie:
        for key in keys:
            path = junie_path(key)
            raw, original = read_settings(path)
            profiles.append((path, raw, original, junie_profile(args.context, key)))
        if args.harden:
            if JUNIE_HOME != (Path.home() / ".junie").absolute():
                raise RuntimeError("Custom JUNIE_HOME: have administrator review config location before hardening")
            raw, original = read_settings(JUNIE_USER_CONFIG)
            profiles.append((JUNIE_USER_CONFIG, raw, original, harden_junie_config(original, keys)))

    binary = find_junie() if configure_junie else None
    qwen_binary = find_qwen() if configure_qwen else None
    ready = True
    if args.check:
        if configure_qwen:
            ready = report_qwen_status(qwen_binary) and ready
        if configure_junie:
            if binary:
                try:
                    version = run(binary, "--version", timeout=60)
                    report("Junie CLI", "PASSED", (version.stdout or version.stderr).strip())
                except (OSError, subprocess.SubprocessError):
                    report("Junie CLI", "FAILED", "version check failed")
                    ready = False
            else:
                report("Junie CLI", "MISSING")
                ready = False
        for model in selected:
            present = model_alias(model) in model_ids
            report(model, "PASSED" if present else "MISSING")
            match = stored_config(model, args.context, flags) if present else False
            report(model + " stored runtime", "PASSED" if match is True else
                   "UNVERIFIED" if match is None else "NEEDS CONFIGURATION")
            ready = ready and present and match is True
        for path, raw, original, desired in profiles:
            matches = raw is not None and original == desired
            report(str(path), "PASSED" if matches else "NEEDS CONFIGURATION")
            ready = ready and matches
        report("Runtime inference", "SKIPPED", "read-only check; no model load requested")
        return 0 if ready else 1

    # Preflight all files before any model/config mutations.
    missing = [m for m in selected if model_alias(m) not in model_ids]
    if LOCAL_MTP_MODEL in missing and not (args.allow_community_model or args.mtp_gguf):
        raise RuntimeError("Missing Qwen3.8 MTP: use --install --enable-mtp --model qwen38 --allow-community-model or provide a reviewed local GGUF")
    if missing and not (args.install or args.pull):
        raise RuntimeError("Models missing; use --install or --apply --pull")
    # A config-only run must not depend on parsing the running-model list.
    # Read back runtime settings first; only check active models if a test or
    # runner mutation will actually be performed.
    runtime_matches = {model: stored_config(model, args.context, flags)
                       if model not in missing else False for model in selected}
    needs_runner_work = args.verify or args.enable_mtp or any(match is not True for match in runtime_matches.values())
    if needs_runner_work:
        active = loaded_models()
        allowed = {model_alias(m) for m in selected}
        if any(model_alias(n) not in allowed for n in active):
            raise RuntimeError("Other models are loaded; stop them manually before setup")
    else:
        report("Running-model inspection", "SKIPPED", "stored runtime configuration already matches")
    if configure_junie:
        if args.install:
            binary = ensure_junie()
        elif binary:
            version = run(binary, "--version", timeout=60)
            report("Junie CLI", "ALREADY INSTALLED", (version.stdout or version.stderr).strip())
        else:
            report("Junie CLI", "MISSING", "profile only; use --install")
    if configure_qwen:
        if args.install:
            qwen_binary = ensure_qwen()
        elif qwen_binary:
            if not report_qwen_status(qwen_binary):
                raise RuntimeError("Existing Qwen Code executable failed its version check")
        else:
            report("Qwen Code CLI", "MISSING", "profile only; use --install --agent qwen")
    for model in selected:
        if model not in missing:
            report(model, "PASSED", "already installed")
        elif model == LOCAL_MTP_MODEL:
            provision_mtp38(args)
        else:
            report(model, "INSTALLING", "large model download")
            docker("pull", model, timeout=7200)
            if model_alias(model) not in {model_alias(m["id"]) for m in api("/models")["data"]}:
                raise RuntimeError(f"Downloaded model not found: {model}")
            report(model, "INSTALLED")

    # Two configured models do not mean two resident models. Only load one at a time.
    for model in selected:
        match = runtime_matches[model]
        if match is True:
            report(model + " stored runtime", "PASSED", "already configured")
        if match is True and not (args.verify or args.enable_mtp):
            report(model + " smoke test", "SKIPPED", "use --verify to repeat")
            continue
        if match is None:
            report(model + " stored runtime", "UNVERIFIED", "readback unavailable; reapplying")
        for active_model in selected:
            unload(active_model)
        if loaded_models():
            raise RuntimeError("Another model is loaded; stop all clients and retry")
        try:
            if match is not True:
                docker("configure", "--context-size", str(args.context), model, "--", *flags)
                report(model + " runtime", "CONFIGURED")
            if args.enable_mtp and stored_config(model, args.context, flags) is not True:
                raise RuntimeError("MTP requires exact runtime configuration readback before inference")
            smoke_test(model, args.context, mtp=args.enable_mtp)
        finally:
            # Release the tested model even on a failed smoke test. Never unload unrelated models.
            unload(model)

    for path, raw, _, desired in profiles:
        save_settings(raw, desired, path)
    report("Setup", "COMPLETE", "stored settings and short smoke tests only; full 96K not validated")
    if args.enable_mtp:
        report("MTP", "VERIFIED", "short synthetic inference only; compare decode rate and memory pressure against Standard mode")
    if args.harden:
        report("Privacy and security", "REVIEW REQUIRED",
               "User defaults only; audit and telemetry unchanged; run --security-check")
    if configure_junie:
        for key in keys:
            print(f"  {shlex.quote(binary or 'junie')} --model custom:{key}-local")
    if configure_qwen:
        print("Qwen Code launch commands (run from an authorized project root):")
        for key in keys:
            print("  " + qwen_launch_command(qwen_binary, key))
        if not qwen_binary:
            print("  Install the executable first with --install --agent qwen.")
    print("Close the current agent session and unload its model before switching models.")
    return 0

if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        # Do not dump settings, API bodies or full logs into the terminal.
        print(f"[FAILED] Setup: {exc}", file=sys.stderr)
        print("If applying, runner state may already have changed; inspect --check and use --apply with the desired profile.", file=sys.stderr)
        sys.exit(1)
