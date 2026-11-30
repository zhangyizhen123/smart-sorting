#!/usr/bin/env bash
# 智能分拣项目：Linux / WSL / macOS 一键配置开发环境
#   bash scripts/setup_env.sh            # CPU 开发环境 + 自检
#   bash scripts/setup_env.sh --skip-checks
# 与 scripts/setup_env.ps1 相同：建 .venv-vision，按 vision/requirements-handoff.txt 锁定版本安装，
# PyTorch 官方源连不上时改用 PyPI 上同版本 torch；不读密钥、不连设备、不训练。
set -euo pipefail
cd "$(dirname "$0")/.."

PY=""
for v in python3.14 python3.13; do
  if command -v "$v" >/dev/null 2>&1; then PY="$v"; break; fi
done
if [ -z "$PY" ] && command -v python3 >/dev/null 2>&1; then
  case "$(python3 -c 'import sys;print("%d.%d"%sys.version_info[:2])')" in 3.13|3.14) PY=python3;; esac
fi
[ -n "$PY" ] || { echo "[setup] 需要 Python 3.13 或 3.14（例如 uv python install 3.13，或 deadsnakes PPA）"; exit 1; }
echo "[setup] 使用 $PY"

[ -x .venv-vision/bin/python ] || "$PY" -m venv .venv-vision
VPY=.venv-vision/bin/python
"$VPY" -m pip install -q --upgrade pip
if ! "$VPY" -m pip install -r vision/requirements-handoff.txt; then
  echo "[setup] PyTorch 官方源安装失败，改用 PyPI 上同版本 torch 重试"
  tmp="$(mktemp)"
  sed -e '/download\.pytorch\.org/d' -e 's/+cpu//' vision/requirements-handoff.txt > "$tmp"
  "$VPY" -m pip install -r "$tmp"
fi
"$VPY" -m pip check
"$VPY" -c "import torch, ultralytics, cv2; print('torch', torch.__version__, '| ultralytics', ultralytics.__version__, '| opencv', cv2.__version__)"

for t in git gcc arm-none-eabi-gcc ssh; do
  if command -v "$t" >/dev/null 2>&1; then echo "[setup] $t 已安装"; else echo "[setup] $t 未安装（gcc: apt install build-essential；arm-none-eabi-gcc: apt install gcc-arm-none-eabi）"; fi
done

[ "${1:-}" = "--skip-checks" ] || exec bash scripts/run_checks.sh
