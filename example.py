"""
HTC — Holistic Trajectory Calibration: Usage Examples
=====================================================
Demonstrates training, calibration, diagnosis, evaluation, and GAC usage.
Run: python example.py
"""

import sys
import io

# 兼容 Windows GBK 终端 — 强制 UTF-8 输出
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore
else:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
from htc_calibrator import (
    HTCCalibrator,
    GeneralAgentCalibrator,
    evaluate_calibrator,
    compute_ece,
    compute_brier_score,
    compute_auroc,
)


# ============================================================
# 辅助: 构造模拟轨迹
# ============================================================

def make_trajectory(quality: str, n_steps: int = 5) -> list:
    """
    制造不同质量的模拟轨迹，用于演示。

    quality:
      "good"      — 置信度随时间收敛
      "declining" — 置信度随时间退化（典型失败模式）
      "unstable"  — 置信度剧烈波动
    """
    rng = np.random.default_rng(hash(quality) % 2**31)
    traj = []
    for i in range(n_steps):
        n_tokens = rng.integers(20, 80)

        if quality == "good":
            base = -0.5 + 0.1 * i           # 逐步收敛
        elif quality == "declining":
            base = -0.2 - 0.3 * i            # 逐步退化
        elif quality == "unstable":
            base = -1.5 + rng.standard_normal() * 1.0
        else:
            base = -1.0

        logprobs_arr = base + rng.standard_normal(n_tokens) * 0.3
        logprobs_arr = np.clip(logprobs_arr, -10.0, -0.001)
        logprobs = [
            {"token": f"tok_{j}", "logprob": float(lp)}
            for j, lp in enumerate(logprobs_arr)
        ]
        traj.append({"logprobs": logprobs})

    return traj


# ============================================================
# Demo 1: 基础训练 + 评估
# ============================================================

def demo_basic():
    print("=" * 60)
    print("Demo 1: 基础训练 + 评估")
    print("=" * 60)

    # 生成训练数据
    train_trajs, train_labels = [], []
    for _ in range(100):
        train_trajs.append(make_trajectory("good"))
        train_labels.append(1)
    for _ in range(100):
        train_trajs.append(make_trajectory("declining"))
        train_labels.append(0)

    # 训练
    cal = HTCCalibrator(regime="lasso")
    cal.fit(train_trajs, train_labels)

    # 评估
    metrics = evaluate_calibrator(cal, train_trajs, train_labels)
    print("\n📊 Training Set Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    return cal


# ============================================================
# Demo 2: 单条轨迹诊断
# ============================================================

def demo_diagnosis(cal: HTCCalibrator):
    print("\n" + "=" * 60)
    print("Demo 2: 单条轨迹诊断")
    print("=" * 60)

    for quality in ["good", "declining", "unstable"]:
        print(f"\n--- {quality.upper()} trajectory ---")
        traj = make_trajectory(quality)
        print(cal.diagnose(traj))


# ============================================================
# Demo 3: 特征重要性
# ============================================================

def demo_feature_importance(cal: HTCCalibrator):
    print("\n" + "=" * 60)
    print("Demo 3: Top-10 特征重要性")
    print("=" * 60)

    for name, weight in cal.get_feature_importance()[:10]:
        print(f"  {name:.<40s} {weight:+.4f}")


# ============================================================
# Demo 4: GAC — 跨领域泛化
# ============================================================

def demo_gac():
    print("\n" + "=" * 60)
    print("Demo 4: GAC — 跨领域零样本校准")
    print("=" * 60)

    # 模拟多领域混合数据
    all_trajs, all_labels = [], []
    for domain in ["math", "coding", "qa"]:
        for _ in range(60):
            all_trajs.append(make_trajectory("good"))
            all_labels.append(1)
        for _ in range(60):
            all_trajs.append(make_trajectory("declining"))
            all_labels.append(0)

    # 预训练
    gac = GeneralAgentCalibrator(regime="lasso")
    gac.pretrain(all_trajs, all_labels)
    print("✓ GAC pretrained on mixed domains")

    # Zero-shot 校准新领域
    test_traj = make_trajectory("unstable")
    result = gac.calibrate(test_traj)
    print(f"  Zero-shot calibrated: {result.calibrated_confidence:.4f}")
    print(f"  Raw confidence:       {result.raw_confidence:.4f}")

    # 不确定性语法
    print("\n📖 Uncertainty Grammar (跨领域通用信号):")
    for name, weight in gac.get_uncertainty_grammar()[:8]:
        print(f"  {name:.<40s} {weight:+.4f}")


# ============================================================
# Demo 5: 置信度门控
# ============================================================

def demo_gating(cal: HTCCalibrator):
    print("\n" + "=" * 60)
    print("Demo 5: 置信度门控决策")
    print("=" * 60)

    for quality in ["good", "declining", "unstable"]:
        traj = make_trajectory(quality)
        result = cal.predict_proba(traj)
        conf = result.calibrated_confidence

        if conf < 0.5:
            action = "🔴 升级至人工审核"
        elif conf < 0.8:
            action = "🟡 标记为重点复核"
        else:
            action = "🟢 自动通过"

        print(f"  {quality:.<12s} → confidence={conf:.4f}  →  {action}")


# ============================================================
# 主入口
# ============================================================

if __name__ == "__main__":
    # Demo 1: 训练
    calibrator = demo_basic()

    # Demo 2: 诊断
    demo_diagnosis(calibrator)

    # Demo 3: 特征重要性
    demo_feature_importance(calibrator)

    # Demo 4: GAC
    demo_gac()

    # Demo 5: 门控
    demo_gating(calibrator)

    print("\n" + "=" * 60)
    print("✅ 全部示例运行完毕")
    print("=" * 60)
