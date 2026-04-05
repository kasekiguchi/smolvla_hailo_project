#!/usr/bin/env python3
"""
test_moonshine.py
Moonshine Tiny 日本語STTの動作確認とレイテンシ計測
Pi5上で実行: python scripts/test_moonshine.py
"""
import time, json, sys, os
from pathlib import Path

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

def test_moonshine_import():
    """Moonshine のimport確認"""
    print("[1/4] Moonshine import テスト...")
    try:
        import moonshine_onnx
        print("  ✓ moonshine_onnx import OK")
        return True
    except ImportError as e:
        print(f"  ✗ import失敗: {e}")
        print("  → pip install moonshine-onnx を実行してください")
        return False

def test_moonshine_model_load():
    """日本語モデルのロード時間計測"""
    print("[2/4] Moonshine 日本語モデルロード...")
    from moonshine_onnx import MoonshineOnnxModel
    
    t0 = time.perf_counter()
    try:
        model = MoonshineOnnxModel(model_name="moonshine/tiny", language="ja")
        elapsed = time.perf_counter() - t0
        print(f"  ✓ モデルロード完了: {elapsed:.2f}s")
        return model, elapsed
    except Exception as e:
        print(f"  ✗ モデルロード失敗: {e}")
        print("  → 利用可能な言語: model_name='moonshine/tiny', language='ja'")
        # Fallback: 英語モデルでテスト
        try:
            print("  → 英語モデルでフォールバック...")
            model = MoonshineOnnxModel(model_name="moonshine/tiny")
            elapsed = time.perf_counter() - t0
            print(f"  ✓ 英語モデルロード完了: {elapsed:.2f}s（日本語は要確認）")
            return model, elapsed
        except Exception as e2:
            print(f"  ✗ フォールバックも失敗: {e2}")
            return None, None

def test_moonshine_inference(model):
    """ダミー音声データで推論レイテンシ計測"""
    print("[3/4] Moonshine 推論レイテンシ計測...")
    import numpy as np
    
    # 2秒のダミー音声（16kHz、無音 + 少しノイズ）
    sample_rate = 16000
    duration = 2.0
    dummy_audio = np.random.randn(int(sample_rate * duration)).astype(np.float32) * 0.01
    
    latencies = []
    for i in range(3):
        t0 = time.perf_counter()
        try:
            result = model.transcribe(dummy_audio)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            latencies.append(elapsed_ms)
            print(f"  run {i+1}: {elapsed_ms:.0f}ms  →  '{result}'")
        except Exception as e:
            print(f"  run {i+1}: エラー — {e}")
    
    if latencies:
        avg = sum(latencies) / len(latencies)
        print(f"  平均: {avg:.0f}ms  {'✓ 合格(<500ms)' if avg < 500 else '✗ 要改善(>=500ms)'}")
        return latencies
    return []

def test_moonshine_microphone():
    """マイクが存在するか確認（録音はしない）"""
    print("[4/4] マイクデバイス確認...")
    try:
        import sounddevice as sd
        devices = sd.query_devices()
        input_devices = [d for d in devices if d['max_input_channels'] > 0]
        if input_devices:
            print(f"  ✓ 入力デバイス {len(input_devices)}件検出:")
            for d in input_devices[:3]:
                print(f"    - {d['name']}")
        else:
            print("  ⚠ 入力デバイスなし（USBマイクを接続してください）")
        return len(input_devices) > 0
    except Exception as e:
        print(f"  ⚠ sounddevice確認失敗: {e}")
        return False

def main():
    print("=" * 50)
    print("Moonshine Tiny 日本語STT テスト")
    print("=" * 50)
    
    results = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "test": "moonshine",
        "import_ok": False,
        "model_load_s": None,
        "inference_latencies_ms": [],
        "avg_latency_ms": None,
        "pass": False,
        "microphone_detected": False
    }
    
    # テスト実行
    results["import_ok"] = test_moonshine_import()
    if not results["import_ok"]:
        print("\n✗ Moonshineのインストールが必要です")
        json.dump(results, open(RESULTS_DIR / "moonshine_results.json", "w"), indent=2)
        sys.exit(1)
    
    model, load_time = test_moonshine_model_load()
    results["model_load_s"] = load_time
    if model is None:
        print("\n✗ モデルのロードに失敗しました")
        json.dump(results, open(RESULTS_DIR / "moonshine_results.json", "w"), indent=2)
        sys.exit(1)
    
    latencies = test_moonshine_inference(model)
    results["inference_latencies_ms"] = latencies
    if latencies:
        results["avg_latency_ms"] = sum(latencies) / len(latencies)
        results["pass"] = results["avg_latency_ms"] < 500
    
    results["microphone_detected"] = test_moonshine_microphone()
    
    # 結果保存
    result_path = RESULTS_DIR / "moonshine_results.json"
    json.dump(results, open(result_path, "w"), indent=2, ensure_ascii=False)
    
    print("\n" + "=" * 50)
    print(f"結果: {'✓ PASS' if results['pass'] else '✗ FAIL'}")
    print(f"平均レイテンシ: {results['avg_latency_ms']:.0f}ms" if results['avg_latency_ms'] else "計測なし")
    print(f"保存先: {result_path}")

if __name__ == "__main__":
    main()
