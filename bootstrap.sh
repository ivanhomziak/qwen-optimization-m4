#!/bin/bash
# Fresh-machine entry point. Run as the normal macOS user, never with sudo.
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")"
fail() { printf '[BLOCKED] %s\n' "$*" >&2; exit 1; }
pass() { printf '[PASSED] %s\n' "$*"; }
[[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]] || fail "Apple Silicon macOS required"
[[ "$(id -u)" != 0 ]] || fail "Run without sudo"
pass "Apple Silicon macOS"
# Check environment before any Docker action, including first-run startup.
for var in DOCKER_HOST DOCKER_CONTEXT MODEL_RUNNER_HOST MODEL_RUNNER_CONTEXT; do
  [[ -z "${!var:-}" ]] || fail "Remote override $var is set; review your approved environment"
done
export PATH="$HOME/.docker/bin:$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
if ! command -v python3 >/dev/null 2>&1 || ! python3 -c 'import sys; sys.exit(sys.version_info < (3,9))' 2>/dev/null; then
  printf '[ACTION REQUIRED] Install Python 3.9+ using the approved macOS installer or developer tools.\n'
  open 'https://www.python.org/downloads/macos/'
  exit 1
fi
pass "Python 3.9+"
if [[ ! -d /Applications/Docker.app && ! -d "$HOME/Applications/Docker.app" ]]; then
  printf '[ACTION REQUIRED] Docker Desktop is missing. Complete the official Apple Silicon installation and license onboarding, then rerun this command.\n'
  open 'https://docs.docker.com/desktop/setup/install/mac-install/'
  exit 1
fi
pass "Docker Desktop application installed"
# setup.py checks actual local engine, port, model, and agent state.
python3 setup.py --self-test
exec python3 setup.py --install --bootstrap --enable-mtp "$@"
