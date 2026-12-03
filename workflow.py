#!/usr/bin/env python3
"""Sequential interactive coding sessions with a verified local model."""
import argparse
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import subprocess
import sys

import setup
from supply_chain import INSTALL_ROOT, reject_symlink_path

ROOT = Path(__file__).resolve().parent
ROLES = {"plan": "qwen38", "implement": "qwen36", "review": "qwen38"}


@contextmanager
def session_lock():
    reject_symlink_path(INSTALL_ROOT)
    INSTALL_ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = INSTALL_ROOT / "workflow.lock"
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another workflow session is active; close it first") from exc
        yield


def review_project_settings(project):
    # These user/project settings can bypass confirmations or start external code.
    # This is a conservative preflight, not a sandbox or complete effective-policy audit.
    system_root = Path("/Library/Application Support/QwenCode")
    paths = [
        Path(os.environ.get("QWEN_CODE_SYSTEM_DEFAULTS_PATH") or system_root / "system-defaults.json"),
        setup.SETTINGS, project / ".qwen" / "settings.json",
        Path(os.environ.get("QWEN_CODE_SYSTEM_SETTINGS_PATH") or system_root / "settings.json"),
    ]
    approval = "default"
    for path in paths:
        _, cfg = setup.read_settings(path)
        tools_cfg = cfg.get("tools", {})
        permissions = cfg.get("permissions", {})
        if not isinstance(tools_cfg, dict) or not isinstance(permissions, dict):
            raise ValueError("Invalid tool permissions object")
        if tools_cfg.get("allowed") or permissions.get("allow"):
            raise RuntimeError("Auto-approved tool rules exist; review/remove them before this workflow")
        if tools_cfg.get("approvalMode") not in (None, "default", "plan"):
            raise RuntimeError("A settings file enables automatic tool approval")
        if tools_cfg.get("approvalMode") == "plan":
            approval = "plan"
        if cfg.get("hooks") or cfg.get("mcpServers"):
            raise RuntimeError("Hooks or MCP servers need separate review before using this launcher")
        if cfg.get("proxy"):
            raise RuntimeError("An agent proxy is configured; review local routing before launch")
        if path != setup.SETTINGS and any(cfg.get(k) for k in
                ("model", "modelProviders", "security", "env", "general")):
            raise RuntimeError("Project/system model, security or environment settings need review")
    return approval


def launch_args(binary, mode, task, approval="default"):
    key = ROLES[mode]
    instructions = (ROOT / "prompts" / (mode + ".md")).read_text()
    return [binary, "--auth-type", "openai", "--model", "docker.io/" + setup.MODELS[key][0],
            "--approval-mode", approval, "--extensions", "none",
            "--append-system-prompt", instructions, "--prompt-interactive", task]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=ROLES)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--task", required=True, help="Task or handoff reference, not credentials")
    parser.add_argument("--context", type=int, choices=setup.CONTEXTS, default=setup.DEFAULT_CONTEXT)
    parser.add_argument("--q8-cache", action="store_true")
    args = parser.parse_args(argv)
    project = args.project.expanduser().resolve(strict=True)
    if not project.is_dir() or project == Path.home() or project == Path("/"):
        parser.error("--project must be a dedicated project directory")
    check = [sys.executable, str(ROOT / "setup.py"), "--check", "--agent", "qwen",
             "--context", str(args.context)]
    if args.q8_cache:
        check.append("--q8-cache")
    with session_lock():
        # Check both profiles at the requested context before changing runner state.
        subprocess.run(check, check=True, timeout=300, cwd=ROOT)
        approval = review_project_settings(project)
        selected = setup.MODELS[ROLES[args.mode]][0]
        allowed = {setup.model_alias(model) for model, _ in setup.MODELS.values()}
        active = setup.loaded_models()
        if any(setup.model_alias(model) not in allowed for model in active):
            raise RuntimeError("An unrelated model is loaded; close its client and unload it first")
        for model in active:
            canonical = next(name for name, _ in setup.MODELS.values()
                             if setup.model_alias(name) == setup.model_alias(model))
            if setup.inspect_model(canonical) is None:
                raise RuntimeError("A loaded model disappeared during verification")
            setup.unload(model)
        if setup.loaded_models():
            raise RuntimeError("Another client loaded a model; close other inference clients")
        if setup.inspect_model(selected) is None:
            raise RuntimeError("Selected model disappeared before launch")
        binary = setup.find_qwen()
        if not binary:
            raise RuntimeError("Pinned Qwen Code is missing; run bootstrap.sh")
        env = os.environ.copy()
        env.update(DMR_API_KEY="not-needed", OPENAI_API_KEY="not-needed",
                   OPENAI_BASE_URL=setup.BASE)
        for name in ("NO_PROXY", "no_proxy"):
            env[name] = ",".join(filter(None, [env.get(name), "localhost", "127.0.0.1"]))
        setup.report(args.mode.upper(), "STARTING", selected + "; confirm edits and shell commands")
        try:
            return subprocess.run(launch_args(binary, args.mode, args.task, approval),
                                  cwd=project, env=env).returncode
        finally:
            setup.unload(selected)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"[FAILED] Workflow: {exc}", file=sys.stderr)
        sys.exit(1)
