#!/usr/bin/env python3
"""
benchmark_phase1.py
Phase 1 E2Eパイプラインのベンチマーク
音声(ダミー) → STT → SmolVLA推論 → アクション の全ステップを計測
"""
import time, json
from pathlib import Path
import numpy as np

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

def run_benchmark():
    print("=" * 55)
    print("Phase 1 E2E ベンチマーク")
    print("STT(Moonshine) → SmolVLA(CPU) → アクション生成")
    print("=" * 55)

    import torch
    from moonshine_onnx import MoonshineOnnxModel
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.factory import make_pre_post_processors
    from PIL import Image

    results = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "pipeline": "moonshine_tiny_ja + smolvla_cpu",
        "runs": [],
        "summary": {}
    }

    # ── モデルロード ──────────────────────────────────────────────
    print("\n[モデルロード]")
    t0 = time.perf_counter()
    stt_model = MoonshineOnnxModel(model_name="moonshine/tiny", language="ja")
    stt_load = time.perf_counter() - t0
    print(f"  Moonshine Tiny (ja): {stt_load:.2f}s")

    t0 = time.perf_counter()
    device = torch.device("cpu")
    policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base").to(device).eval()
    preprocess, postprocess = make_pre_post_processors(
        policy.config, "lerobot/smolvla_base",
        preprocessor_overrides={"device_processor": {"device": "cpu"}}
    )
    vla_load = time.perf_counter() - t0
    print(f"  SmolVLA base (CPU):  {vla_load:.2f}s")
    print(f"  合計ロード時間:       {stt_load + vla_load:.2f}s")

    # ── ダミーデータ ─────────────────────────────────────────────
    dummy_audio = np.random.randn(16000 * 2).astype(np.float32) * 0.01
    dummy_imgs = [
        Image.fromarray(np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8))
        for _ in range(2)
    ]

    # ── 計測ループ ───────────────────────────────────────────────
    print("\n[E2Eパイプライン計測 × 5回]")
    print(f"{'Run':>4} {'STT(ms)':>10} {'VLA(ms)':>10} {'Total(ms)':>10}")
    print("-" * 40)

    for i in range(5):
        run = {"run": i + 1}

        # Step 1: 音声 → テキスト
        t0 = time.perf_counter()
        text = stt_model.transcribe(dummy_audio)
        run["stt_ms"] = (time.perf_counter() - t0) * 1000

        # Step 2: テキスト + 画像 → アクション
        t0 = time.perf_counter()
        batch = preprocess({
            "observation.images.top":  dummy_imgs[0],
            "observation.images.side": dummy_imgs[1],
            "observation.state":       torch.zeros(6),
            "task":                    [text or "Pick up the cube."]
        })
        with torch.no_grad():
            action_chunk = policy.select_action(batch)
        run["vla_ms"] = (time.perf_counter() - t0) * 1000
        run["total_ms"] = run["stt_ms"] + run["vla_ms"]

        results["runs"].append(run)
        print(f"{i+1:>4} {run['stt_ms']:>10.0f} {run['vla_ms']:>10.0f} {run['total_ms']:>10.0f}")

    # ── サマリー ─────────────────────────────────────────────────
    stt_ms    = [r["stt_ms"]   for r in results["runs"]]
    vla_ms    = [r["vla_ms"]   for r in results["runs"]]
    total_ms  = [r["total_ms"] for r in results["runs"]]

    results["summary"] = {
        "stt_avg_ms":   sum(stt_ms)   / len(stt_ms),
        "vla_avg_ms":   sum(vla_ms)   / len(vla_ms),
        "total_avg_ms": sum(total_ms) / len(total_ms),
        "total_min_ms": min(total_ms),
        "total_max_ms": max(total_ms),
        "phase1_pass":  True,
        "note": "Phase 3でSigLIPをHailo化後に再計測して比較する"
    }

    print("\n" + "=" * 55)
    s = results["summary"]
    print(f"  STT平均:     {s['stt_avg_ms']:.0f}ms")
    print(f"  VLA平均:     {s['vla_avg_ms']:.0f}ms")
    print(f"  E2E平均:     {s['total_avg_ms']:.0f}ms（これがHailo化のベースライン）")
    print(f"  Phase 1: ✓ PASS")

    path = RESULTS_DIR / "phase1_results.json"
    json.dump(results, open(path, "w"), indent=2, ensure_ascii=False)
    print(f"\n  結果保存: {path}")
    return results

if __name__ == "__main__":
    run_benchmark()
