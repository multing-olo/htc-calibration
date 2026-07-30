"""
HTC (Holistic Trajectory Calibration) — 完整 Python 实现
=========================================================
论文: Agentic Confidence Calibration (Salesforce AI Research, 2026)
arXiv: 2601.15778

核心思路: 从 Agent 的完整执行轨迹中提取 48 维过程级诊断特征，
用轻量线性模型将原始置信度校准为真实的成功概率。

轨迹输入格式:
trajectory = [
    {  # Step 1
        "logprobs": [ {"token": "Let", "logprob": -0.1}, {"token": "'s", "logprob": -0.05}, ... ],
        # 可选: "action_type": "reasoning" | "tool_call" | "output"
    },
    {  # Step 2
        "logprobs": [...],
    },
    ...
]

依赖: numpy, scipy, scikit-learn
"""

import math
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
import numpy as np
from scipy import stats as sp_stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score


# ============================================================
# 第 1 部分: 特征提取器
# ============================================================

@dataclass
class StepStats:
    """单步统计量 —— 对一步内所有 token log-probability 计算"""
    mean: float
    std: float
    entropy: float          # 步内 token 概率分布的熵
    min_logprob: float
    max_logprob: float
    skewness: float         # 分布偏度
    kurtosis: float         # 分布峰度
    concentration: float    # 概率集中度 (top-2 tokens 占比)
    n_tokens: int


def _compute_step_stats(logprobs: List[Dict]) -> StepStats:
    """对一步内的所有 token log-prob 做统计汇总"""
    if not logprobs:
        return StepStats(0, 0, 0, 0, 0, 0, 0, 0, 0)

    # log-prob → probability
    logprobs_arr = np.array([lp["logprob"] for lp in logprobs])
    probs = np.exp(logprobs_arr)
    probs = np.clip(probs, 1e-15, 1.0)  # 防溢出

    # 基本统计
    mean_lp = float(np.mean(logprobs_arr))
    std_lp = float(np.std(logprobs_arr))
    min_lp = float(np.min(logprobs_arr))
    max_lp = float(np.max(logprobs_arr))

    # 熵: H = -sum(p_i * log(p_i))
    entropy = -np.sum(probs * np.log(probs)) if len(probs) > 0 else 0.0

    # 偏度 & 峰度
    if len(probs) >= 3 and np.std(probs) > 1e-8:
        skewness = float(sp_stats.skew(probs))
        kurtosis = float(sp_stats.kurtosis(probs, fisher=True))
    else:
        skewness, kurtosis = 0.0, 0.0

    # 概率集中度: top-2 tokens 的占比
    top2 = np.sort(probs)[-2:]
    concentration = float(np.sum(top2)) if len(top2) > 0 else 0.0

    return StepStats(
        mean=mean_lp, std=std_lp, entropy=float(entropy),
        min_logprob=min_lp, max_logprob=max_lp,
        skewness=skewness, kurtosis=kurtosis,
        concentration=concentration,
        n_tokens=len(logprobs)
    )


# ============================================================
# 第 2 部分: 48 维特征提取
# ============================================================

class HTCFeatureExtractor:
    """
    从 Agent 轨迹中提取 48 维过程级诊断特征。

    四大家族:
    F0-F18   : Cross-Step Dynamics (19 维) — 置信度跨步演化
    F19-F32  : Positional Indicator (14 维) — 首/末步诊断信号
    F33-F42  : Intra-Step Stability  (10 维) — 步内波动模式
    F43-F47  : Structure Attribute   ( 5 维) — 宏观形态指标
    """

    N_FEATURES = 48

    def extract(self, trajectory: List[Dict]) -> np.ndarray:
        """
        Args:
            trajectory: List of steps, each step has "logprobs" key
        Returns:
            np.ndarray of shape (48,) — the feature vector
        """
        # 1. 逐步计算统计量
        step_stats_list = [
            _compute_step_stats(step["logprobs"])
            for step in trajectory
        ]
        n_steps = len(step_stats_list)
        if n_steps == 0:
            return np.zeros(self.N_FEATURES)

        # 构建跨步数组
        means   = np.array([s.mean for s in step_stats_list])
        stds    = np.array([s.std for s in step_stats_list])
        entrops = np.array([s.entropy for s in step_stats_list])
        concs   = np.array([s.concentration for s in step_stats_list])
        mins    = np.array([s.min_logprob for s in step_stats_list])
        maxs    = np.array([s.max_logprob for s in step_stats_list])
        skews   = np.array([s.skewness for s in step_stats_list])
        kurts   = np.array([s.kurtosis for s in step_stats_list])
        n_tokens_arr = np.array([s.n_tokens for s in step_stats_list])

        features = []

        # --------------------------------------------------
        # Family 1: Cross-Step Dynamics (F0-F18, 19 features)
        # 核心思路: 对每条跨步序列做一阶差分、二阶差分、趋势统计
        # --------------------------------------------------
        dyn_signals = {
            "mean": means,
            "entropy": entrops,
            "concentration": concs,
            "max_logprob": maxs,
        }

        for name, signal in dyn_signals.items():
            # 跨步均值 & 标准差
            features.append(float(np.mean(signal)))           # mean across steps
            features.append(float(np.std(signal)))            # std across steps
            # 一阶差分(梯度)统计
            if n_steps >= 2:
                diff1 = np.diff(signal)
                features.append(float(np.mean(diff1)))       # mean gradient
                features.append(float(np.std(diff1)))        # gradient volatility
            else:
                features.extend([0.0, 0.0])
            # 首末差值
            features.append(float(signal[-1] - signal[0]))   # total drift

        # 已添加: 4信号 × 5维 = 20维 → 截取前19维 (按论文，Dynamics 共19维)
        # 移除最后一个 total drift (concentration) → 变为19维
        features = features[:19]  # F0-F18

        # --------------------------------------------------
        # Family 2: Positional Indicator (F19-F32, 14 features)
        # 核心思路: 第一步和最后一步的完整快照
        # --------------------------------------------------
        def _position_snapshot(stats: StepStats) -> List[float]:
            return [
                stats.mean,
                stats.entropy,
                stats.concentration,
                stats.skewness,
                stats.kurtosis,
                stats.n_tokens,
                stats.min_logprob,
            ]

        first_snap = _position_snapshot(step_stats_list[0])           # F19-F25 (7 features)
        last_snap  = _position_snapshot(step_stats_list[-1])          # F26-F32 (7 features)
        features.extend(first_snap)
        features.extend(last_snap)
        # → F19-F32 (14 features)

        # --------------------------------------------------
        # Family 3: Intra-Step Stability (F33-F42, 10 features)
        # 核心思路: 步内波动幅度的跨步聚合
        # --------------------------------------------------
        # 各步 std 的分布特征
        features.append(float(np.mean(stds)))            # F33: mean within-step std
        features.append(float(np.std(stds)))             # F34: std of within-step stds
        features.append(float(np.min(stds)))             # F35: min stability (most stable step)
        features.append(float(np.max(stds)))             # F36: max instability (most volatile step)

        # 各步熵的分布特征
        features.append(float(np.mean(entrops)))         # F37: mean entropy
        features.append(float(np.max(entrops)))          # F38: max entropy

        # 偏度 & 峰度的跨步统计
        features.append(float(np.mean(skews)))           # F39: mean skewness
        features.append(float(np.std(skews)))            # F40: skewness variation
        features.append(float(np.mean(kurts)))           # F41: mean kurtosis
        features.append(float(np.max(np.abs(kurts))))    # F42: extreme kurtosis

        # → F33-F42 (10 features)

        # --------------------------------------------------
        # Family 4: Structure Attribute (F43-F47, 5 features)
        # 核心思路: 轨迹宏观形态
        # --------------------------------------------------
        features.append(float(n_steps))                  # F43: total steps
        features.append(float(np.sum(n_tokens_arr)))     # F44: total tokens
        features.append(float(np.mean(n_tokens_arr)))    # F45: avg tokens per step
        features.append(float(np.std(n_tokens_arr)))     # F46: token count variation
        # F47: 步间 token 数的不均匀度 (变异系数)
        if np.mean(n_tokens_arr) > 0:
            features.append(float(np.std(n_tokens_arr) / np.mean(n_tokens_arr)))
        else:
            features.append(0.0)

        # → F43-F47 (5 features)

        result = np.array(features, dtype=np.float64)
        # 安全检查
        result = np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)

        assert len(result) == self.N_FEATURES, \
            f"Expected {self.N_FEATURES} features, got {len(result)}"

        return result

    def extract_batch(self, trajectories: List[List[Dict]]) -> np.ndarray:
        """批量提取特征矩阵 X ∈ R^(N × 48)"""
        return np.stack([self.extract(t) for t in trajectories])


# ============================================================
# 第 3 部分: HTC 校准器
# ============================================================

@dataclass
class CalibrationResult:
    """单条轨迹的校准输出"""
    calibrated_confidence: float    # 校准后置信度 ∈ [0,1]
    raw_confidence: float           # 原始平均置信度（用于对比）
    features: np.ndarray            # 48 维特征向量（用于诊断）
    feature_contributions: Optional[Dict[int, float]] = None  # 各维特征贡献


class HTCCalibrator:
    """
    HTC 校准器 —— 支持两种正则化模式。

    HTC-Full  (regime="ridge"): L2 正则化，保留全部 48 维特征
    HTC-Reduced (regime="lasso"): L1 正则化，自动稀疏选择 15-25 维
    """

    def __init__(
        self,
        regime: str = "lasso",      # "ridge" | "lasso"
        C: float = 1.0,             # 正则化强度的倒数 (sklearn convention)
        random_state: int = 42,
    ):
        if regime == "ridge":
            self.model = LogisticRegression(
                penalty="l2", C=C, solver="lbfgs",
                max_iter=5000, random_state=random_state
            )
        elif regime == "lasso":
            self.model = LogisticRegression(
                penalty="l1", C=C, solver="saga",
                max_iter=5000, random_state=random_state
            )
        else:
            raise ValueError(f"Unknown regime: {regime}")

        self.regime = regime
        self.extractor = HTCFeatureExtractor()
        self.scaler = StandardScaler()
        self._fitted = False
        self._feature_names = self._build_feature_names()

    @staticmethod
    def _build_feature_names() -> List[str]:
        """构建 48 维特征的可读名称"""
        names = []
        # Dynamics (F0-F18)
        dyn_signals = ["mean_lp", "entropy", "concentration", "max_lp"]
        for sig in dyn_signals:
            names.append(f"dyn_{sig}_cross_mean")
            names.append(f"dyn_{sig}_cross_std")
            names.append(f"dyn_{sig}_grad_mean")
            names.append(f"dyn_{sig}_grad_std")
            names.append(f"dyn_{sig}_drift")
        names = names[:19]  # 截取到19维

        # Position (F19-F32)
        first_labels = ["mean", "entropy", "concentration", "skewness", "kurtosis", "n_tokens", "min_lp"]
        last_labels  = ["mean", "entropy", "concentration", "skewness", "kurtosis", "n_tokens", "min_lp"]
        for lab in first_labels:
            names.append(f"pos_first_{lab}")
        for lab in last_labels:
            names.append(f"pos_last_{lab}")

        # Stability (F33-F42)
        names.extend([
            "stab_mean_std", "stab_std_of_std", "stab_min_std", "stab_max_std",
            "stab_mean_entropy", "stab_max_entropy",
            "stab_mean_skew", "stab_std_skew", "stab_mean_kurt", "stab_extreme_kurt",
        ])

        # Structure (F43-F47)
        names.extend([
            "struct_n_steps", "struct_total_tokens", "struct_avg_tokens",
            "struct_std_tokens", "struct_cv_tokens",
        ])

        return names

    def fit(
        self,
        trajectories: List[List[Dict]],
        labels: List[int],          # 1 = success, 0 = failure
        calibrate_C: bool = False,
    ) -> "HTCCalibrator":
        """
        训练 HTC 校准器。

        Args:
            trajectories: 标注轨迹列表
            labels: 二元成功标签
            calibrate_C: 是否通过交叉验证搜索最优正则化强度
        """
        X = self.extractor.extract_batch(trajectories)
        y = np.array(labels)

        # 标准化
        X_scaled = self.scaler.fit_transform(X)

        # 可选: 搜索最优 C
        if calibrate_C:
            best_score, best_C = -np.inf, self.model.C
            for c in [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]:
                self.model.C = c
                scores = cross_val_score(self.model, X_scaled, y, cv=3, scoring="neg_brier_score")
                mean_score = scores.mean()
                if mean_score > best_score:
                    best_score = mean_score
                    best_C = c
            self.model.C = best_C

        self.model.fit(X_scaled, y)
        self._fitted = True

        # 报告稀疏度
        if self.regime == "lasso":
            n_nonzero = int(np.sum(self.model.coef_[0] != 0))
            print(f"[HTC-Reduced] Selected {n_nonzero}/{self.extractor.N_FEATURES} features")

        return self

    def predict_proba(self, trajectory: List[Dict]) -> CalibrationResult:
        """对单条轨迹输出校准置信度"""
        if not self._fitted:
            raise RuntimeError("HTCCalibrator not fitted yet")

        x = self.extractor.extract(trajectory)
        x_scaled = self.scaler.transform(x.reshape(1, -1))

        calib_conf = float(self.model.predict_proba(x_scaled)[0, 1])

        # 原始置信度（所有 token log-prob 的均值→概率）
        all_logprobs = []
        for step in trajectory:
            for lp in step.get("logprobs", []):
                all_logprobs.append(np.exp(lp["logprob"]))
        raw_conf = float(np.mean(all_logprobs)) if all_logprobs else 0.5

        # 特征贡献（仅线性模型可解释）
        contributions = None
        if self.model.coef_.shape[1] == self.extractor.N_FEATURES:
            contrib = {}
            for i, (w, fname) in enumerate(zip(self.model.coef_[0], self._feature_names)):
                contrib[i] = float(w * x_scaled[0, i])
            # 按绝对值排序取 top-10
            contributions = dict(
                sorted(contrib.items(), key=lambda kv: abs(kv[1]), reverse=True)[:10]
            )

        return CalibrationResult(
            calibrated_confidence=calib_conf,
            raw_confidence=raw_conf,
            features=x,
            feature_contributions=contributions,
        )

    def predict_proba_batch(self, trajectories: List[List[Dict]]) -> np.ndarray:
        """批量校准"""
        X = self.extractor.extract_batch(trajectories)
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)[:, 1]

    def get_feature_importance(self) -> List[Tuple[str, float]]:
        """获取特征重要性排序（按权重绝对值）"""
        weights = self.model.coef_[0]
        ranked = sorted(
            zip(self._feature_names, weights),
            key=lambda x: abs(x[1]), reverse=True
        )
        return ranked

    def diagnose(self, trajectory: List[Dict]) -> str:
        """对单条轨迹生成人类可读的诊断报告"""
        result = self.predict_proba(trajectory)
        lines = []
        lines.append(f"Calibrated confidence: {result.calibrated_confidence:.4f}")
        lines.append(f"Raw confidence:      {result.raw_confidence:.4f}")
        lines.append(f"Confidence shift:    {result.calibrated_confidence - result.raw_confidence:+.4f}")

        if result.calibrated_confidence < 0.5:
            lines.append("[HIGH-RISK] High-risk trajectory -- escalate to human review")
        elif result.calibrated_confidence < 0.8:
            lines.append("[MEDIUM] Moderate confidence -- suggest additional verification")
        else:
            lines.append("[SAFE] High confidence -- can be used directly")

        if result.feature_contributions:
            lines.append("\nTop-5 feature contributions:")
            for feat_idx, contrib in list(result.feature_contributions.items())[:5]:
                sign = "+" if contrib > 0 else ""
                lines.append(f"  {self._feature_names[feat_idx]}: {sign}{contrib:.4f}")

        return "\n".join(lines)


# ============================================================
# 第 4 部分: 评估指标
# ============================================================

def compute_ece(confidences: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """
    Expected Calibration Error (ECE)
    将 [0,1] 分为 n_bins 个桶，计算各桶内 avg_confidence 与 accuracy 的加权绝对差
    """
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences > bins[i]) & (confidences <= bins[i + 1])
        n_in_bin = mask.sum()
        if n_in_bin > 0:
            avg_conf = confidences[mask].mean()
            acc = labels[mask].mean()
            ece += (n_in_bin / len(confidences)) * abs(avg_conf - acc)
    return float(ece)


def compute_brier_score(confidences: np.ndarray, labels: np.ndarray) -> float:
    """Brier Score: (1/N) * sum((p_i - y_i)^2)"""
    return float(np.mean((confidences - labels) ** 2))


def compute_auroc(confidences: np.ndarray, labels: np.ndarray) -> float:
    """AUROC: 区分成功/失败轨迹的能力"""
    from sklearn.metrics import roc_auc_score
    # 处理全正/全负的退化情况
    if len(np.unique(labels)) < 2:
        return 1.0
    return float(roc_auc_score(labels, confidences))


def evaluate_calibrator(
    calibrator: HTCCalibrator,
    trajectories: List[List[Dict]],
    labels: List[int],
) -> Dict[str, float]:
    """一站式评估校准器"""
    confidences = calibrator.predict_proba_batch(trajectories)
    labels_arr = np.array(labels)

    return {
        "ECE": compute_ece(confidences, labels_arr),
        "Brier_Score": compute_brier_score(confidences, labels_arr),
        "AUROC": compute_auroc(confidences, labels_arr),
        "mean_confidence": float(np.mean(confidences)),
        "accuracy": float(np.mean(labels_arr)),
    }


# ============================================================
# 第 5 部分: General Agent Calibrator (GAC)
# ============================================================

class GeneralAgentCalibrator:
    """
    跨领域通用校准器。

    论文方案: 在多个源领域数据集上预训练 HTC 校准器，
    然后直接部署到新领域（zero-shot），无需重训练。
    """

    def __init__(self, regime: str = "lasso"):
        self.calibrator = HTCCalibrator(regime=regime)

    def pretrain(
        self,
        all_trajectories: List[List[Dict]],
        all_labels: List[int],
    ) -> "GeneralAgentCalibrator":
        """在混合数据集上预训练"""
        self.calibrator.fit(all_trajectories, all_labels)
        return self

    def calibrate(self, trajectory: List[Dict]) -> CalibrationResult:
        """在新领域直接校准（无需微调）"""
        return self.calibrator.predict_proba(trajectory)

    def get_uncertainty_grammar(self) -> List[Tuple[str, float]]:
        """
        返回「不确定性语法」—— 跨领域通用的诊断信号排序。
        论文发现，预训练后 Position 和 Stability 特征在各领域间
        保持一致的预测力，形成一种可迁移的「可靠性元语言」。
        """
        return self.calibrator.get_feature_importance()


# ============================================================
# 第 6 部分: 使用示例
# ============================================================

def demo():
    """端到端使用示例"""

    # --- 构造模拟轨迹数据 ---
    # 每条轨迹: List of steps, each step has "logprobs" key
    def make_trajectory(quality: str, n_steps: int = 5) -> List[Dict]:
        """制造不同质量的模拟轨迹"""
        np.random.seed(hash(quality) % 2**31)
        traj = []
        for i in range(n_steps):
            n_tokens = np.random.randint(20, 80)

            if quality == "good":
                # Good trajectory: logprobs start around -0.5, converge to -0.1
                base = -0.5 + 0.1 * i
            elif quality == "declining":
                # Declining: starts confident (-0.2), then degrades (-2.0)
                base = -0.2 - 0.3 * i
            elif quality == "unstable":
                # Unstable: erratic swings
                base = -1.5 + np.random.randn() * 1.0
            else:
                base = -1.0

            logprobs_arr = base + np.random.randn(n_tokens) * 0.3
            # Clip to valid range for logprobs (all must be <= 0)
            logprobs_arr = np.clip(logprobs_arr, -10.0, -0.001)
            logprobs = [
                {"token": f"tok_{j}", "logprob": float(lp)}
                for j, lp in enumerate(logprobs_arr)
            ]
            traj.append({"logprobs": logprobs, "action_type": "reasoning"})
        return traj

    # 生成训练数据
    train_trajs = []
    train_labels = []
    for _ in range(50):
        train_trajs.append(make_trajectory("good"))
        train_labels.append(1)
    for _ in range(50):
        train_trajs.append(make_trajectory("declining"))
        train_labels.append(0)

    # 训练 HTC-Reduced
    cal = HTCCalibrator(regime="lasso")
    cal.fit(train_trajs, train_labels)

    # 评估
    metrics = evaluate_calibrator(cal, train_trajs, train_labels)
    print("=== Training Set Evaluation ===")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    # 测试单条新轨迹
    print("\n=== Diagnosis Example ===")
    test_traj = make_trajectory("unstable")
    print(cal.diagnose(test_traj))

    # 特征重要性
    print("\n=== Top-10 Feature Importance ===")
    for name, weight in cal.get_feature_importance()[:10]:
        print(f"  {name}: {weight:+.4f}")

    # 训练 GAC (泛化校准器)
    print("\n=== GAC Pretraining ===")
    gac = GeneralAgentCalibrator(regime="lasso")
    gac.pretrain(train_trajs, train_labels)
    result = gac.calibrate(test_traj)
    print(f"GAC calibrated confidence: {result.calibrated_confidence:.4f}")


if __name__ == "__main__":
    demo()
