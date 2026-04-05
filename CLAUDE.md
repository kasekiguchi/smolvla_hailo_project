# SmolVLA + Hailo Pipeline — Phase 1: Baseline検証

## プロジェクト概要
Raspberry Pi 5 (8GB) + Hailo-8 AI HAT+ 26TOPS + SO-101アームを使った
音声指示ロボット制御システムの構築。

**現フェーズ**: Phase 1 — Pi5 CPU上でSmolVLA + Moonshine Tinyの動作確認とレイテンシ計測

## 環境
- **開発PC**: x86 Linux または macOS（このClaude Codeを実行している環境）
- **ターゲット**: Raspberry Pi 5 (8GB RAM, ARM64, Raspberry Pi OS Bookworm 64-bit)
- **Pi5 IPアドレス**: 環境変数 PI5_HOST で指定（例: export PI5_HOST=192.168.1.xx）
- **Pi5 ユーザー**: pi（または ubuntu）

## Phase 1 のゴール
以下が全て確認できたらPhase 1完了:

1. [ ] Pi5にLeRobot + SmolVLA依存関係がインストールされている
2. [ ] Pi5にMoonshine Tiny（日本語モデル）がインストールされている
3. [ ] SmolVLA推論がCPUで動作する（ダミー入力でもOK）
4. [ ] Moonshine Tinyで日本語STTが動作する（<500ms）
5. [ ] E2E計測スクリプトで各ステップのレイテンシが記録される

## Phase 1 合格基準
- Moonshine Tiny 日本語STT: < 500ms
- SmolVLA CPU推論（action chunk生成）: 計測・記録（速度は問わない）
- エラーなく完走すること

## ディレクトリ構成
```
smolvla_hailo_project/
├── CLAUDE.md              # このファイル
├── scripts/
│   ├── setup_pi5.sh       # Pi5環境セットアップ（Pi5上で実行）
│   ├── test_moonshine.py  # Moonshine Tiny日本語STTテスト
│   ├── test_smolvla.py    # SmolVLA CPU推論テスト（ダミー入力）
│   └── benchmark_phase1.py # E2E計測スクリプト
├── deploy/
│   └── sync_to_pi5.sh     # rsyncで開発PC→Pi5へファイル転送
└── results/
    └── phase1_results.json # 計測結果（自動生成）
```

## 実行の進め方
Claude Codeは以下の順で作業してください:

### Step 1: スクリプト生成（開発PCで実行）
全スクリプトを生成する。

### Step 2: Pi5への転送
```bash
bash deploy/sync_to_pi5.sh
```

### Step 3: Pi5でセットアップ
```bash
ssh pi@$PI5_HOST "bash ~/smolvla_project/scripts/setup_pi5.sh"
```

### Step 4: Pi5でテスト実行
```bash
ssh pi@$PI5_HOST "cd ~/smolvla_project && python scripts/test_moonshine.py"
ssh pi@$PI5_HOST "cd ~/smolvla_project && python scripts/test_smolvla.py"
ssh pi@$PI5_HOST "cd ~/smolvla_project && python scripts/benchmark_phase1.py"
```

### Step 5: 結果を開発PCに取得
```bash
scp pi@$PI5_HOST:~/smolvla_project/results/phase1_results.json results/
```

## 重要な注意事項
- Pi5のIPアドレスは作業開始前にユーザーに確認すること
- SmolVLAのモデルダウンロードは初回のみ時間がかかる（約1.8GB）
- setup_pi5.sh は冪等に設計すること（何度実行しても安全）
- エラーが出たらログを保存して診断すること
- SO-101アームは今フェーズでは不要（ダミーアクションでOK）

## 依存パッケージ（Pi5）
```
# Python 3.10+
lerobot[smolvla,feetech]   # SmolVLA + サーボ制御
moonshine-onnx             # Moonshine Tiny（ONNX版、CPU向け）
sounddevice                # マイク入力
numpy, torch (CPU build)
```

## 参考リポジトリ
- LeRobot: https://github.com/huggingface/lerobot
- Moonshine: https://github.com/moonshine-ai/moonshine
- SmolVLA docs: https://huggingface.co/docs/lerobot/en/smolvla
