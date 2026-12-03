#!/usr/bin/env python3
"""Install local Qwen3.6/Qwen3.8 profiles on an authorized macOS runner."""
import argparse
import copy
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
from supply_chain import (install_qwen, managed_qwen, model_digest,
                          pinned_model_ref, verify_model_identity)

MODEL = "ai/qwen3.6:35b-a3b-q4_K_M"
MODEL_ID = "docker.io/" + MODEL
MODELS = {"qwen36": (MODEL, "Qwen3.6"), "qwen38": ("ai/qwen3.8:27b-q4_K_M", "Qwen3.8")}
DEFAULT_CONTEXT = 32768
CONTEXTS = (32768, 40960, 49152, 65536, 98304)
QWEN_OUTPUT_TOKENS = 8192
QWEN_COMPACTION_THRESHOLD = 0.50
BASE = "http://127.0.0.1:12434/engines/v1"
SETTINGS = Path.home() / ".qwen" / "settings.json"
JUNIE_USER_CONFIG = Path.home() / ".junie" / "config.json"
JUNIE_HOME = Path(os.environ.get("JUNIE_HOME") or str(Path.home() / ".junie")).expanduser().absolute()
def junie_path(key):
    return JUNIE_HOME / "models" / f"{key}-local.json"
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
    if key == "qwen38":
        aliases |= {"ai/qwen3.8:latest", "docker.io/ai/qwen3.8:latest",
                    "ai/qwen3.8", "docker.io/ai/qwen3.8"}
    if model.endswith(":latest"):
        aliases |= {model[:-7], "docker.io/" + model[:-7]}
    matches = [e for e in entries if isinstance(e.get("id"), str) and e["id"] in aliases]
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
        if isinstance(old.get("id"), str) and old["id"] in aliases:
            if not inserted:
                new_entries.append(entry)
                inserted = True
        else:
            new_entries.append(old)
    if not inserted:
        new_entries.append(entry)
    providers["openai"] = new_entries
    obj(obj(cfg, "security"), "auth")["selectedType"] = "openai"
    obj(cfg, "model").update(name=model_id, baseUrl=BASE)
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
        report(str(path), "UNCHANGED")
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
        raise RuntimeError("Optional Junie is missing. Install it from JetBrains first, "
                           "or use --agent qwen for the checksum-pinned installation.")
    version = run(binary, "--version", timeout=60)
    report("Junie CLI", "ALREADY INSTALLED" if installed else "INSTALLED",
           (version.stdout or version.stderr).strip())
    return binary

def find_qwen():
    # Use this repository's pinned standalone release, independent of PATH.
    return managed_qwen()

def ensure_qwen():
    binary = find_qwen()
    installed = bool(binary)
    if not binary:
        print("Installing pinned official Qwen Code archive after SHA256 verification...", flush=True)
        binary = install_qwen()
    version = run(binary, "--version", timeout=60)
    report("Qwen Code CLI", "ALREADY INSTALLED" if installed else "INSTALLED",
           (version.stdout or version.stderr).strip())
    return binary

def qwen_launch_command(binary, key):
    # Explicit model and provider selection; placeholder is only for local DMR.
    model = "docker.io/" + MODELS[key][0]
    return "DMR_API_KEY=not-needed " + shlex.join(
        [binary or "qwen", "--auth-type", "openai", "--model", model,
         "--approval-mode", "default"])

def report_qwen_status(binary):
    if not binary:
        report("Qwen Code CLI", "MISSING", "use --install --agent qwen")
        return False
    try:
        version = run(binary, "--version", timeout=60)
    except (OSError, subprocess.SubprocessError):
        report("Qwen Code CLI", "FAILED", "version check failed")
        return False
    report("Qwen Code CLI", "ALREADY INSTALLED", (version.stdout or version.stderr).strip())
    return True

def report(component, state, detail=""):
    print(f"[{state}] {component}" + (f" — {detail}" if detail else ""), flush=True)

def model_alias(name):
    name = name.lower().removeprefix("docker.io/")
    # A digest pull can remain the first tag exposed by DMR's model/ps APIs.
    for model, _ in MODELS.values():
        if name in (model_digest(model), pinned_model_ref(model).lower().removeprefix("docker.io/")):
            return model.lower()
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
    # Both legacy and current allow lists bypass confirmation in default mode.
    tools_cfg["allowed"] = []
    obj(result, "permissions")["allow"] = []
    obj(result, "general")["enableAutoUpdate"] = False
    obj(result, "agents")["crossSessionMessaging"] = False
    # Set privacy defaults for new profiles. Preserve explicit existing policy.
    for section, key in PRIVACY_FIELDS:
        obj(result, section).setdefault(key, False)
    return result

def inspect_model(model):
    result = docker("inspect", model, check=False)
    if result.returncode:
        if re.search(r"not found|does not exist|no such model", result.stderr + result.stdout, re.I):
            return None
        raise RuntimeError(f"Cannot inspect {model}; check Docker Model Runner")
    payload = json.loads(result.stdout)
    verify_model_identity(payload, model)
    return payload

def pull_locked_model(model):
    docker("pull", pinned_model_ref(model), timeout=7200)
    # Tag a verified local digest, never fetch a moving tag as a fallback.
    digest = model_digest(model)
    verify_model_identity(json.loads(docker("inspect", digest).stdout), model)
    docker("tag", digest, "docker.io/" + model)
    if inspect_model(model) is None:
        raise RuntimeError("Pinned model was downloaded but its local tag is missing")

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

def smoke_test(model, context):
    before = docker("logs", timeout=60)
    pattern = r"n_slots\s*=\s*(\d+).*?n_ctx_slot\s*=\s*(\d+)"
    prior = re.findall(pattern, before.stdout + before.stderr)
    started = datetime.datetime.now()
    response = api("/chat/completions", {
        "model": "docker.io/" + model,
        "messages": [{"role": "user", "content": "Reply with OK."}],
        "max_tokens": 512, "stream": False}, timeout=600)
    choices = response.get("choices", [])
    if not choices or not isinstance(choices[0].get("message"), dict):
        raise RuntimeError("Unexpected completion response")
    message = choices[0]["message"]
    if not (message.get("content") or message.get("reasoning_content")):
        raise RuntimeError("Empty completion")
    after = docker("logs", timeout=60)
    actual = re.findall(pattern, after.stdout + after.stderr)
    names = loaded_models()
    if not names or any(model_alias(n) != model_alias(model) for n in names):
        raise RuntimeError("Cannot attribute runtime confirmation to the selected model")
    if len(actual) <= len(prior) or actual[-1] != ("1", str(context)):
        raise RuntimeError("Fresh n_slots=1 / n_ctx_slot confirmation not found; inspect runner logs")
    report(model, "PASSED", f"short inference; slots=1, context={context}; "
           f"{(datetime.datetime.now()-started).total_seconds():.1f}s")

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
    for context in CONTEXTS:
        j = junie_profile(context)
        assert j["id"] == MODEL_ID
        assert j["baseUrl"] == BASE + "/chat/completions"
        assert j["apiType"] == "OpenAICompletion"
        assert j["maxContextLength"] == context
        assert "apiKey" not in j
        assert "primaryModel" not in j and "fasterModel" not in j
    both = combined_profile(original, DEFAULT_CONTEXT, list(MODELS))
    assert both["model"]["name"] == MODEL_ID
    assert combined_profile(both, DEFAULT_CONTEXT, list(MODELS)) == both
    for key, (model, _) in MODELS.items():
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
    with patch.object(module, "find_qwen", return_value=None), \
         patch.object(module, "run", return_value=version), \
         patch.object(module, "install_qwen", return_value="/test/qwen") as installer:
        assert ensure_qwen() == "/test/qwen"
        installer.assert_called_once_with()
    assert report_qwen_status(None) is False
    with patch.object(module, "run", side_effect=subprocess.TimeoutExpired("qwen", 60)):
        assert report_qwen_status("/test/qwen") is False
    for key in MODELS:
        command = shlex.split(qwen_launch_command("/path with spaces/qwen", key))
        assert command == ["DMR_API_KEY=not-needed", "/path with spaces/qwen",
                           "--auth-type", "openai", "--model", "docker.io/" + MODELS[key][0],
                           "--approval-mode", "default"]
    assert QWEN_COMPACTION_THRESHOLD == 0.50
    assert QWEN_OUTPUT_TOKENS == 8192
    assert both["context"]["autoCompactThreshold"] == QWEN_COMPACTION_THRESHOLD
    for key in MODELS:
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
    sample = combined_profile({}, DEFAULT_CONTEXT, list(MODELS))
    sample["privacy"] = {"usageStatisticsEnabled": False}
    sample["telemetry"] = {"enabled": True, "logPrompts": "false"}
    sample["mcpServers"] = {}
    rows = dict(qwen_security_findings(sample, list(MODELS)))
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
        assert all(hardened[field][key] == value for key, value in original[field].items())
    assert original["tools"]["approvalMode"] == "yolo"
    assert harden_qwen_config(hardened) == hardened
    assert harden_qwen_config({"tools": {"approvalMode": "plan"}})["tools"]["approvalMode"] == "plan"
    j_original = {"brave": True, "auto-update": True, "hooks": {"sentinel": []},
                  "mcp-locations": ["approved"], "provider": "approved"}
    j = harden_junie_config(j_original, list(MODELS))
    assert j["brave"] is False and j["model"] == "custom:qwen36-local"
    assert harden_junie_config(j, list(MODELS)) == j
    for field in ("auto-update", "hooks", "mcp-locations", "provider"):
        assert j[field] == j_original[field]
    assert harden_junie_config({}, ["qwen38"])["model"] == "custom:qwen38-local"
    assert dict(junie_user_security_findings(j))["Junie stored brave mode"] == "CONFIRMATION CONFIGURED"
    extra = combined_profile({}, DEFAULT_CONTEXT, list(MODELS))
    assert dict(qwen_security_findings(extra, list(MODELS)))["Qwen Code additional stored model routes"] == "NO ADDITIONAL DECLARATIONS"
    extra["modelProviders"]["openai"].append({"id": [], "baseUrl": BASE})
    assert dict(qwen_security_findings(extra, list(MODELS)))["Qwen Code additional stored model routes"] == "REVIEW REQUIRED"
    extra["modelProviders"]["openai"].pop()
    extra["modelProviders"]["anthropic"] = [{"id": "test-external"}]
    assert dict(qwen_security_findings(extra, list(MODELS)))["Qwen Code additional stored model routes"] == "REVIEW REQUIRED"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true", help="apply after closing all agent sessions")
    mode.add_argument("--self-test", action="store_true", help="test configuration and temporary files")
    mode.add_argument("--install", action="store_true", help="install selected agent CLIs and models if missing")
    mode.add_argument("--check", action="store_true", help="read-only diagnostics; nonzero if not fully configured")
    mode.add_argument("--security-check", action="store_true", help="read-only static privacy review; exit 2 pending security approval")
    parser.add_argument("--context", type=int, choices=CONTEXTS,
                        default=DEFAULT_CONTEXT)
    parser.add_argument("--model", choices=["both", "qwen36", "qwen38"], default="both")
    parser.add_argument("--pull", action="store_true", help="download missing selected models")
    parser.add_argument("--agent", choices=["both", "junie", "qwen"], default="qwen")
    parser.add_argument("--q8-cache", action="store_true", help="experimental quantized K/V cache")
    parser.add_argument("--verify", action="store_true", help="repeat short inference even if configured")
    parser.add_argument("--harden", action="store_true", default=True,
                        help="compatibility flag; confirmation defaults are now always applied")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        security_self_test()
        print("Static security-review self-tests passed.")
        return
    if args.security_check:
        if args.pull or args.verify or args.q8_cache:
            parser.error("--security-check cannot download, run inference or configure cache")
        keys = list(MODELS) if args.model == "both" else [args.model]
        return security_check(keys, args.agent)
    if args.check and (args.pull or args.verify):
        parser.error("--check cannot download or run inference")
    keys = list(MODELS) if args.model == "both" else [args.model]
    selected = [MODELS[key][0] for key in keys]
    configure_junie = args.agent in ("both", "junie")
    configure_qwen = args.agent in ("both", "qwen")
    flags = ["--parallel", "1"]
    if args.q8_cache:
        flags += ["--flash-attn", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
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
    if not shutil.which("docker"):
        raise RuntimeError("Install and start Docker Desktop with Model Runner enabled")
    for key in ("DOCKER_HOST", "DOCKER_CONTEXT", "MODEL_RUNNER_HOST", "MODEL_RUNNER_CONTEXT",
                "DEFAULT_REGISTRY", "INSECURE_REGISTRY"):
        if os.environ.get(key):
            raise RuntimeError(f"Unset {key} only after verifying you are using local Docker Desktop")
    if run("docker", "context", "show").stdout.strip() != "desktop-linux":
        raise RuntimeError("Use the authorized local Docker Desktop context")
    report("Docker CLI / desktop-linux context", "VERIFIED")
    memory = int(run("sysctl", "-n", "hw.memsize").stdout.strip())
    report("Physical memory", "VERIFIED", f"{memory / 1024**3:.0f} GiB")
    if memory < 32 * 1024**3:
        raise RuntimeError("These Q4 profiles target a 32 GiB or larger Mac")
    if args.context > 40960:
        report("Context above 40K", "WARNING", "experimental on 32 GiB, especially dense Qwen3.8")
    status = docker("status").stdout
    if not re.search(r"llama\.cpp\s+Running", status, re.I):
        raise RuntimeError("Native llama.cpp runner not reported running; inspect docker model status")
    report("Docker Model Runner / llama.cpp", "RUNNING")
    try:
        api("/models")["data"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError("Verify authorized local Model Runner TCP support on port 12434") from exc
    # Inspect identities before installing software, configuring or loading models.
    installed_models = {model: inspect_model(model) is not None for model in selected}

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
                    report("Junie CLI", "ALREADY INSTALLED", (version.stdout or version.stderr).strip())
                except (OSError, subprocess.SubprocessError):
                    report("Junie CLI", "FAILED", "version check failed")
                    ready = False
            else:
                report("Junie CLI", "MISSING")
                ready = False
        for model in selected:
            present = installed_models[model]
            report(model, "ALREADY INSTALLED" if present else "MISSING")
            match = stored_config(model, args.context, flags) if present else False
            report(model + " stored runtime", "CONFIGURED" if match is True else
                   "UNVERIFIED" if match is None else "NEEDS CONFIGURATION")
            ready = ready and present and match is True
        for path, raw, original, desired in profiles:
            matches = raw is not None and original == desired
            report(str(path), "UNCHANGED" if matches else "NEEDS CONFIGURATION")
            ready = ready and matches
        report("Runtime inference", "SKIPPED", "read-only check; no model load requested")
        return 0 if ready else 1

    # Preflight all files before any model/config mutations.
    missing = [m for m in selected if not installed_models[m]]
    if missing and not (args.install or args.pull):
        raise RuntimeError("Models missing; use --install or --apply --pull")
    # A config-only run must not depend on parsing the running-model list.
    # Read back runtime settings first; only check active models if a test or
    # runner mutation will actually be performed.
    runtime_matches = {model: stored_config(model, args.context, flags)
                       if model not in missing else False for model in selected}
    needs_runner_work = args.verify or any(match is not True for match in runtime_matches.values())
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
            report(model, "ALREADY INSTALLED")
        else:
            report(model, "INSTALLING", "large model download")
            pull_locked_model(model)
            report(model, "INSTALLED")
        report(model + " manifest digest", "VERIFIED", model_digest(model))

    # Two configured models do not mean two resident models. Only load one at a time.
    for model in selected:
        if inspect_model(model) is None:
            raise RuntimeError("Selected model disappeared before configuration")
        match = runtime_matches[model]
        if match is True and not args.verify:
            report(model + " stored runtime", "UNCHANGED")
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
            smoke_test(model, args.context)
        finally:
            # Release the tested model even on a failed smoke test. Never unload unrelated models.
            unload(model)

    for path, raw, _, desired in profiles:
        save_settings(raw, desired, path)
    report("Setup", "COMPLETE", f"stored {args.context // 1024}K settings; full-context stress test still required")
    if args.harden:
        report("Privacy and security", "REVIEW REQUIRED",
               "User defaults only; existing explicit telemetry policy preserved; run --security-check")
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
