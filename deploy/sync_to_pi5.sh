#!/bin/bash
# deploy/sync_to_pi5.sh
# 開発PC → Pi5 へプロジェクトファイルを転送
# 実行前: export PI5_HOST=192.168.x.x

set -e

if [ -z "$PI5_HOST" ]; then
    echo "エラー: PI5_HOSTが設定されていません"
    echo "実行: export PI5_HOST=<Pi5のIPアドレス>"
    exit 1
fi

PI5_USER="${PI5_USER:-pi}"
REMOTE="${PI5_USER}@${PI5_HOST}:~/smolvla_project/"

echo "転送先: $REMOTE"
rsync -avz --progress \
    --exclude='.venv' \
    --exclude='__pycache__' \
    --exclude='*.pyc' \
    --exclude='.git' \
    "$(dirname "$0")/../" \
    "$REMOTE"

echo "✓ 転送完了"
echo ""
echo "次のステップ:"
echo "  ssh ${PI5_USER}@${PI5_HOST} 'bash ~/smolvla_project/scripts/setup_pi5.sh'"
