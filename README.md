<!--
  ╔══════════════════════════════════════════════════════════╗
  ║  HTC — Holistic Trajectory Calibration                  ║
  ║  Agentic Confidence Calibration (Salesforce AI, 2026)   ║
  ╚══════════════════════════════════════════════════════════╝
-->

<h1 align="center">🎯 HTC — Holistic Trajectory Calibration</h1>
<h3 align="center">From "I think I'm right" to "I know I'm right"</h3>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.9+-blue" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT License">
  <img src="https://img.shields.io/badge/paper-arXiv:2601.15778-b31b1b" alt="arXiv:2601.15778">
</p>

---

## What is HTC?

HTC diagnoses whether an **LLM agent's final output** can be trusted — by analyzing its **entire execution trajectory**, not just the final answer.

It extracts **48 process-level features** from token log-probabilities across all steps, then uses a lightweight linear calibrator to turn raw confidence into **true success probability**.

### The Core Insight

> An agent's "thinking process" contains far more reliability information than its final output alone.

> ⚠️ **注意：这是一个测试 Skill，仅供学习和实验用途。**

A hesitant start + rushed ending? A sudden confidence reversal mid-trajectory? Unusually high entropy within a step? These are all **classic failure signatures** that HTC catches — before the agent returns a confident but wrong answer.

---

## Installation

```bash
pip install -r requirements.txt
```

Or directly:

```bash
pip install numpy scipy scikit-learn
```

**Zero dependencies beyond the Python data science stack.** No PyTorch, no transformers, no GPU needed.

---

## Quick Start (60 seconds)

```python
from htc_calibrator import HTCCalibrator

# 1. Collect trajectories from your agent (each step must have token logprobs)
trajectories = [...]
labels = [1, 0, 1, ...]  # 1=success, 0=failure

# 2. Train
cal = HTCCalibrator(regime="lasso")  # "ridge" for full 48D, "lasso" for sparse
cal.fit(trajectories, labels)

# 3. Calibrate
result = cal.predict_proba(new_trajectory)
print(f"Calibrated: {result.calibrated_confidence:.3f}")

# 4. Act on it
if result.calibrated_confidence < 0.5:
    escalate_to_human()
```

---

## How It Works

```
Agent executes trajectory T
│  Step₁(logprobs) → Step₂(logprobs) → ... → Stepₙ(logprobs)
│
├── HTCFeatureExtractor: T → x ∈ ℝ⁴⁸
│   ├── F0-F18:  Cross-Step Dynamics    (19D) — confidence gradient, trend, reversal
│   ├── F19-F32: Positional Indicators  (14D) — first/last step snapshots
│   ├── F33-F42: Intra-Step Stability   (10D) — within-step entropy, volatility
│   └── F43-F47: Structure Attributes   (5D)  — step count, token-length patterns
│
└── HTCCalibrator: x → calibrated confidence ∈ [0,1]
    ├── HTC-Full:    Ridge(L2) — all 48 features
    ├── HTC-Reduced: Lasso(L1) — auto-selects 15-25 most diagnostic
    └── GAC:         Zero-shot cross-domain deployment
```

---

## Feature Families

### 🔄 Cross-Step Dynamics (19 features)
How does confidence **evolve** across steps? Captures degradation, gradient reversals (agent changing its mind), and drift between initial and final confidence.

### 📍 Positional Indicators (14 features)
**Strongest single signal.** First-step and last-step snapshots. A hesitant start + rushed ending is a classic failure pattern.

### 📊 Intra-Step Stability (10 features)
Within-step token distribution shape. High entropy = uncertainty. High kurtosis (spiky distribution) = possible hallucination.

### 🏗️ Structure Attributes (5 features)
Macroscopic trajectory shape. Unusually long trajectories with high step-count variance often mean the agent is stuck in a loop.

---

## API Reference

### `HTCCalibrator`

```python
cal = HTCCalibrator(regime="lasso", C=1.0, random_state=42)

# Train
cal.fit(trajectories, labels, calibrate_C=False)

# Predict single trajectory
result: CalibrationResult = cal.predict_proba(trajectory)
# result.calibrated_confidence  : float ∈ [0,1]
# result.raw_confidence          : float ∈ [0,1]
# result.feature_contributions   : dict of top-10 contributing features

# Batch predict
confidences = cal.predict_proba_batch(trajectories)

# Feature importance
cal.get_feature_importance()  # → List[(name, weight)]

# Human-readable diagnosis
print(cal.diagnose(trajectory))
```

### `GeneralAgentCalibrator` (GAC)

```python
gac = GeneralAgentCalibrator(regime="lasso")

# Pretrain on multi-domain mix
gac.pretrain(all_trajectories, all_labels)

# Zero-shot deploy to NEW domain — no retraining needed
result = gac.calibrate(new_domain_trajectory)

# The "uncertainty grammar" — features that generalize across domains
for name, weight in gac.get_uncertainty_grammar()[:10]:
    print(f"  {name}: {weight:+.4f}")
```

### Evaluation

```python
from htc_calibrator import evaluate_calibrator, compute_ece

metrics = evaluate_calibrator(cal, test_trajectories, test_labels)
# → {"ECE": 0.031, "Brier_Score": 0.15, "AUROC": 0.87, ...}

# Individual metrics
ece = compute_ece(confidences, labels, n_bins=10)
```

---

## Trajectory Input Format

```python
trajectory = [
    {
        "logprobs": [
            {"token": "Let", "logprob": -0.1},
            {"token": "'s", "logprob": -0.05},
            ...
        ],
        "action_type": "reasoning"  # optional
    },
    {  # Step 2
        "logprobs": [...],
    },
    ...
]
```

Each trajectory is a list of steps. Each step must have a `"logprobs"` key containing token-level log-probabilities from the LLM API.

---

## Compatibility

| LLM Provider | logprobs Support | HTC Compatible |
|--------------|:-----------------:|:--------------:|
| OpenAI       | ✅ | ✅ |
| DeepSeek     | ✅ | ✅ |
| Qwen         | ✅ | ✅ |
| Llama (vLLM) | ✅ | ✅ |
| Claude       | ❌ | ❌ |

| Agent Framework | HTC Compatible |
|-----------------|:--------------:|
| LangChain       | ✅ |
| LangGraph       | ✅ |
| CrewAI          | ✅ |
| AutoGen         | ✅ |
| Custom / no framework | ✅ |

---

## Performance

| Metric | Value |
|--------|-------|
| Feature extraction | < 3ms per trajectory |
| Calibration inference | < 1ms |
| Training data needed | ~300-500 labeled trajectories |
| Memory footprint | ~2MB (model weights) |
| ECE (reported in paper) | As low as **0.031** |

---

## When NOT to Use

- **Claude API only** — no logprobs available
- **Single-step LLM calls** — overkill; use simple temperature scaling instead
- **Fewer than ~100 labeled trajectories** — HTC-Reduced (Lasso) helps, but results degrade below 50/class
- **Need graded quality scores (1-5)** — HTC outputs binary success/failure probability only

---

## Citation

```bibtex
@article{zhang2026agentic,
  title={Agentic Confidence Calibration},
  author={Zhang et al.},
  journal={arXiv preprint arXiv:2601.15778},
  year={2026},
  organization={Salesforce AI Research}
}
```

---

## License

MIT — see [LICENSE](LICENSE) for details.
