#!/bin/bash
# setup_pi5.sh
# Pi5環境セットアップスクリプト（冪等設計 — 何度実行しても安全）
# 実行: bash ~/smolvla_project/scripts/setup_pi5.sh

set -e
LOG_FILE="$HOME/smolvla_project/results/setup_log.txt"
mkdir -p "$HOME/smolvla_project/results"

log() { echo "[$(date '+%H:%M:%S')] $1" | tee -a "$LOG_FILE"; }

log "=== SmolVLA + Moonshine セットアップ開始 ==="
log "Pi5 RAM: $(free -h | awk '/^Mem:/{print $2}')"
log "OS: $(uname -a)"

# ── 1. システム依存関係 ────────────────────────────────────────────
log "--- システムパッケージ更新 ---"
sudo apt-get update -qq
sudo apt-get install -y -qq \
    python3-pip python3-venv git \
    portaudio19-dev libsndfile1 ffmpeg \
    libopenblas-dev libatlas-base-dev \
    v4l-utils

# ── 2. Python仮想環境 ─────────────────────────────────────────────
VENV="$HOME/smolvla_project/.venv"
if [ ! -d "$VENV" ]; then
    log "--- Python仮想環境を作成 ---"
    python3 -m venv "$VENV"
fi
source "$VENV/bin/activate"
pip install --upgrade pip -q

# ── 3. PyTorch (CPU build for ARM64) ─────────────────────────────
log "--- PyTorch CPU版インストール ---"
pip install torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cpu -q \
    || log "WARNING: PyTorch install failed, trying default..."
    
# ── 4. LeRobot + SmolVLA ─────────────────────────────────────────
log "--- LeRobot インストール ---"
if [ ! -d "$HOME/lerobot" ]; then
    git clone --depth 1 https://github.com/huggingface/lerobot.git "$HOME/lerobot"
fi
cd "$HOME/lerobot"
git pull -q
pip install -e ".[smolvla,feetech]" -q
cd "$HOME/smolvla_project"

# ── 5. Moonshine (ONNX版 — CPU向け軽量) ─────────────────────────
log "--- Moonshine インストール ---"
pip install moonshine-onnx sounddevice scipy -q

# ── 6. その他ユーティリティ ───────────────────────────────────────
pip install numpy Pillow opencv-python-headless -q

# ── 7. インストール確認 ───────────────────────────────────────────
log "--- インストール確認 ---"
python3 -c "import torch; print(f'  PyTorch: {torch.__version__}')" 2>&1 | tee -a "$LOG_FILE"
python3 -c "import lerobot; print(f'  LeRobot: OK')" 2>&1 | tee -a "$LOG_FILE"
python3 -c "import moonshine_onnx; print(f'  Moonshine: OK')" 2>&1 | tee -a "$LOG_FILE"

log "=== セットアップ完了 ==="
log "ログ: $LOG_FILE"
