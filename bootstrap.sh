#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
# Forward only profile options; do not allow an install action to become a dry run.
for arg in "$@"; do
  case "$arg" in
    --apply|--check|--self-test|--security-check|--install)
      printf '%s\n' 'bootstrap.sh performs installation. Use setup.py for other actions.' >&2
      exit 2
      ;;
  esac
done
python3 setup.py --self-test
python3 -m unittest discover -s tests -q
python3 setup.py --install "$@"
