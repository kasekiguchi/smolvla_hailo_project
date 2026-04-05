#!/usr/bin/env python3
"""
test_smolvla.py
SmolVLA CPU推論の動作確認とレイテンシ計測
Pi5上で実行: python scripts/test_smolvla.py

SO-101アームは不要。ダミー入力で動作確認する。
"""
import time, json, sys
from pathlib import Path
import numpy as np

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# SO-101の状態次元（6DOF）
STATE_DIM = 6
# カメラ解像度
IMG_W, IMG_H = 640, 480

def test_import():
    print("[1/4] SmolVLA import テスト...")
    try:
        import torch
        print(f"  ✓ PyTorch {torch.__version__} (CPU: {not torch.cuda.is_available()})")
        
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        print("  ✓ SmolVLAPolicy import OK")
        return True
    except ImportError as e:
        print(f"  ✗ import失敗: {e}")
        print("  → pip install -e '.[smolvla]' を lerobot/ ディレクトリで実行してください")
        return False

def test_model_load():
    print("[2/4] SmolVLA モデルロード（初回はHFからダウンロード ~1.8GB）...")
    import torch
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.factory import make_pre_post_processors

    t0 = time.perf_counter()
    device = torch.device("cpu")
    model_id = "lerobot/smolvla_base"
    
    try:
        policy = SmolVLAPolicy.from_pretrained(model_id).to(device).eval()
        elapsed = time.perf_counter() - t0
        
        params = sum(p.numel() for p in policy.parameters()) / 1e6
        print(f"  ✓ ロード完了: {elapsed:.1f}s  パラメータ: {params:.0f}M")
        
        preprocess, postprocess = make_pre_post_processors(
            policy.config, model_id,
            preprocessor_overrides={"device_processor": {"device": "cpu"}}
        )
        return policy, preprocess, postprocess, elapsed
    except Exception as e:
        print(f"  ✗ ロード失敗: {e}")
        return None, None, None, None

def make_dummy_batch():
    """SO-101向けのダミー入力バッチを作成"""
    import torch
    from PIL import Image
    
    # ランダムカラー画像2枚（topカメラ・sideカメラ）
    img1 = Image.fromarray(np.random.randint(0, 255, (IMG_H, IMG_W, 3), dtype=np.uint8))
    img2 = Image.fromarray(np.random.randint(0, 255, (IMG_H, IMG_W, 3), dtype=np.uint8))
    
    return {
        "observation.images.top":   img1,
        "observation.images.side":  img2,
        "observation.state":        torch.zeros(STATE_DIM),
        "task":                     ["Pick up the red cube and place it in the box."]
    }

def test_inference(policy, preprocess, postprocess):
    print("[3/4] SmolVLA 推論レイテンシ計測（ダミー入力）...")
    import torch
    
    latencies = []
    
    for i in range(3):
        dummy = make_dummy_batch()
        
        # 前処理
        t0 = time.perf_counter()
        try:
            batch = preprocess(dummy)
            
            with torch.no_grad():
                action_chunk = policy.select_action(batch)
            
            actions = postprocess(action_chunk) if postprocess else action_chunk
            elapsed_ms = (time.perf_counter() - t0) * 1000
            latencies.append(elapsed_ms)
            
            action_shape = np.array(actions).shape if not isinstance(actions, np.ndarray) else actions.shape
            print(f"  run {i+1}: {elapsed_ms:.0f}ms  アクション shape: {action_shape}")
            
        except Exception as e:
            print(f"  run {i+1}: エラー — {e}")
            # 詳細デバッグ
            import traceback
            traceback.print_exc()
    
    if latencies:
        avg = sum(latencies) / len(latencies)
        print(f"  平均: {avg:.0f}ms（参考値、Phase 3でHailo加速後と比較）")
    
    return latencies

def test_memory_usage():
    print("[4/4] メモリ使用量確認...")
    try:
        import psutil
        proc = psutil.Process()
        mem_mb = proc.memory_info().rss / 1024 / 1024
        total_mb = psutil.virtual_memory().total / 1024 / 1024
        avail_mb = psutil.virtual_memory().available / 1024 / 1024
        print(f"  プロセス使用: {mem_mb:.0f}MB")
        print(f"  システム空き: {avail_mb:.0f}MB / {total_mb:.0f}MB")
        status = "✓ OK" if avail_mb > 500 else "⚠ メモリ不足気味"
        print(f"  {status}")
        return {"process_mb": mem_mb, "available_mb": avail_mb, "total_mb": total_mb}
    except ImportError:
        print("  ⚠ psutil未インストール（pip install psutil）")
        return {}

def main():
    print("=" * 50)
    print("SmolVLA CPU推論テスト")
    print("=" * 50)
    
    results = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "test": "smolvla_cpu",
        "import_ok": False,
        "model_load_s": None,
        "inference_latencies_ms": [],
        "avg_latency_ms": None,
        "memory": {},
        "pass": False
    }
    
    results["import_ok"] = test_import()
    if not results["import_ok"]:
        json.dump(results, open(RESULTS_DIR / "smolvla_results.json", "w"), indent=2)
        sys.exit(1)
    
    policy, preprocess, postprocess, load_time = test_model_load()
    results["model_load_s"] = load_time
    if policy is None:
        json.dump(results, open(RESULTS_DIR / "smolvla_results.json", "w"), indent=2)
        sys.exit(1)
    
    latencies = test_inference(policy, preprocess, postprocess)
    results["inference_latencies_ms"] = latencies
    if latencies:
        results["avg_latency_ms"] = sum(latencies) / len(latencies)
        results["pass"] = True  # レイテンシに関わらず動作すればPhase1合格
    
    results["memory"] = test_memory_usage()
    
    result_path = RESULTS_DIR / "smolvla_results.json"
    json.dump(results, open(result_path, "w"), indent=2, ensure_ascii=False)
    
    print("\n" + "=" * 50)
    print(f"結果: {'✓ PASS（動作確認OK）' if results['pass'] else '✗ FAIL'}")
    print(f"CPU推論レイテンシ: {results['avg_latency_ms']:.0f}ms" if results['avg_latency_ms'] else "計測なし")
    print(f"→ これがPhase 3でのHailo加速のベースラインになります")
    print(f"保存先: {result_path}")

if __name__ == "__main__":
    main()
