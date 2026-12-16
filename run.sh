#!/usr/bin/env bash
# usage: ./run.sh <name> <train.py args...>   (background; log in runs/<name>.log)
set -e
cd "$(dirname "$0")"
. .venv/bin/activate
name=$1; shift
mkdir -p runs
XLA_PYTHON_CLIENT_PREALLOCATE=false nohup python -u train.py --out runs/$name "$@" > runs/$name.log 2>&1 &
echo $! > runs/$name.pid
