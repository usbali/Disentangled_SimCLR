# 🔬 Disentangled SimCLR: A Case Study in Self-Supervised Representation Learning

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Learning from Failure: A Comprehensive Case Study in Disentangled Representation Learning on MNIST**

> *"Three days taught us what months of reading couldn't: Theory without practice is blind, loss curves can lie, features must be monitored, and architecture is destiny."*

## 📝 Overview

This project explores **disentangled representation learning** by extending SimCLR (a state-of-the-art contrastive learning framework) to learn separate feature spaces for digit identity, rotation, and color. While the model ultimately achieved only 67% digit accuracy and severe feature entanglement, the **real value lies in the systematic failure analysis and deep insights gained**.

### The Goal
Build a model that learns **truly independent feature spaces**:

| Feature Space | Should Encode | Should NOT Encode |
|---------------|---------------|-------------------|
| **Digit Features** | Digit identity (0-9) | Rotation, color |
| **Rotation Features** | Rotation angle (0°, 90°, 180°, 270°) | Digit, color |
| **Color Features** | Color (10 colors) | Digit, rotation |

### The Reality
After 50 epochs of training, we achieved:
-  **67.8% digit accuracy** (target: >97%)
-  **61.7% rotation accuracy** (target: >92%)
-  **41-62% cross-task prediction** (target: <20%)
-  **0.38 feature variance** (healthy features, but misused)
-  **0.89 feature similarity** (completely entangled!)

##  Architecture (What We Built)
Input Image (32×32×3)
↓
ResNet18 Encoder (512-dim)
↓
Shared Features (h)
↓
┌───────┼───────┬───────────┐
↓       ↓       ↓           ↓
Digit Rotation Color Projector
Head    Head   Head (Contrastive)
(64-dim) (32-dim) (32-dim) (128-dim)
↓            ↓         ↓
Digit      Rotation      Color
Prediction Prediction  Prediction

### The Critical Flaw
All task heads **shared the same input features** (`h`), giving them no incentive to learn different representations. The gradient signals competed rather than specialized.

## 📊 Results: What Actually Happened

### Final Performance

| Metric | Our Result | Target | Gap |
|--------|------------|--------|-----|
| Digit Accuracy | 67.83% | >97% | -30% |
| Rotation Accuracy | 61.72% | >92% | -30% |
| digit_from_rotation | 41.11% | <20% | +21% |
| rotation_from_digit | 61.54% | <20% | +41% |
| Feature Variance | 0.38 | >0.3 | ✓ PASS |
| Final Total Loss | 3.30 | <2.5 | ✗ |

### Loss Progression (The Deception)

| Epoch | Total Loss | Digit Loss | Rot Loss | Digit Acc | Rot Acc |
|-------|------------|------------|----------|-----------|---------|
| 0 | 4.22 | 0.888 | 1.030 | ~40% | ~40% |
| 10 | 3.48 | 0.303 | 0.972 | ~55% | ~52% |
| 20 | 3.41 | 0.255 | 0.965 | ~60% | ~57% |
| 30 | 3.36 | 0.217 | 0.953 | ~64% | ~60% |
| 40 | 3.31 | 0.183 | 0.945 | ~66% | ~61% |
| 50 | 3.30 | 0.180 | 0.949 | 67.8% | 61.7% |

**Critical Insight:** Digit loss decreased by **80%**, but accuracy improved by only **27%**. Loss curves can lie!

### Feature Entanglement Evidence
Feature Similarity Matrix:
Digit Feat   Rotation Feat  Color Feat
Digit Feat    1.00 0.89 0.87
Rotation Feat 0.89 1.00 0.91
Color Feat    0.87 0.91 1.00

**All features are >0.85 similar!** They're almost identical.

### Gradient Starvation

| Head | Gradient Norm (Epoch 0) | Gradient Norm (Epoch 10) | Status |
|------|------------------------|--------------------------|--------|
| Digit | 0.0057 | 0.0045 | ✓ Learning |
| Rotation | 0.00066 | 0.00065 | ❌ Starved (10x smaller) |
| Color | 0.0 | 0.0 | ❌ Dead |

## 🔍 Deep Dive: Why It Failed

### Failure Mode #1: Shared Feature Bottleneck

**The Problem:** All task heads received the exact same input features.

**Why It Failed:**
- Without separation pressure, all heads learned the same representations
- The model found a local minimum: reuse features for all tasks
- This is the "lazy" solution – minimal effort, minimal loss

**Mathematical Explanation:**
Let h be shared features
Let f_digit(h) and f_rot(h) be head functions

Total Loss = L_digit(f_digit(h)) + 0.1 × L_rot(f_rot(h))

The optimal solution: make h good for digit (weight 1.0)
Ignore rotation (weight 0.1)
Result: rotation head learns to use digit features


### Failure Mode #2: Imbalanced Loss Weights

**The Problem:** Loss weights were arbitrarily set (digit=1.0, rotation=0.1).

**Why It Failed:**
- Gradient magnitude scales with loss weight
- Rotation gradients were 10× smaller than digit gradients
- The rotation head was starved of learning signal

**Evidence:**
dL_total/dθ = dL_digit/dθ + 0.1 × dL_rot/dθ
Rotation contribution was swamped by digit noise


### Failure Mode #3: No Separation Mechanism

**The Problem:** No explicit constraint encouraged features to be different.

**Why It Failed:**
- Neural networks naturally learn correlated features
- Without pressure to be different, features collapse to similarity
- The model took the path of least resistance

**Information Theory Perspective:**
Mutual Information I(z_digit; rotation) = 0.41 bits (should be near 0)
Mutual Information I(z_rotation; digit) = 0.62 bits (should be near 0)


### Failure Mode #4: Wrong Augmentation Strength

**The Problem:** Initial augmentations were too weak.

| Augmentation Scale | Positive Sim | Negative Sim | Δ (Pos-Neg) |
|--------------------|--------------|--------------|-------------|
| (0.9, 1.0) | 0.85 | 0.82 | 0.03 |
| (0.7, 1.0) | 0.77 | 0.74 | 0.03 |
| (0.5, 1.0) | 0.68 | 0.65 | 0.03 |
| (0.3, 1.0) | 0.58 | **-0.46** | **1.04** |

**Critical Insight:** Negative similarity **must be negative**. We only achieved this at scale=0.3, discovered too late.

## 💡 What We Learned: 10 Key Lessons

### Lesson 1: Architecture > Hyperparameters
No amount of tuning can compensate for poor architecture.

### Lesson 2: Features Must Be Monitored
We watched loss decrease and thought "it's working!" But the features were useless.

### Lesson 3: Loss Curves Can Lie
Cross-entropy loss can decrease while accuracy stagnates or even decreases. Loss measures confidence, not correctness.

### Lesson 4: Balance Losses or Nothing Learns
Arbitrary loss weights lead to gradient starvation. Use learnable weights.

### Lesson 5: Add Explicit Separation Pressure
Without constraints, features naturally collapse to similarity.

### Lesson 6: Monitor Everything, Early and Often
By epoch 10, cross-task was already >30%. We didn't detect this until day 3.

### Lesson 7: Progressive Training Beats Joint Training
Training all tasks together from scratch leads to interference and poor local minima.

### Lesson 8: Gradient Norms Reveal Health
If rotation gradients are 10× smaller than digit gradients, something is wrong.

### Lesson 9: Feature Variance Prevents Collapse
Low feature variance (<0.1) indicates feature collapse. We had good variance (0.38) but poor accuracy.

### Lesson 10: Documentation is Science
Systematic documentation of failures is as valuable as successes.

## 🔧 What We Should Have Done (The Right Way)

### Phase 0: Architecture Design
Phase 1: Progressive Training Protocol
Phase	Epochs	What to Train	Target
1	1-5	Digit head only	Digit acc >90%
2	6-10	Add rotation (freeze digit)	Rot acc >80%
3	11-15	Add color (freeze others)	Color acc >80%
4	16-25	Add contrastive loss	Cross-task <30%
5	26-35	Add separation losses	Cross-task <20%
6	36-50	Fine-tune all	Final push to 97%

Temperature Tuning Guide
Positive Similarity	Recommended τ	Effect
>0.8	 0.5-0.7	Too high → lower temp
0.5-0.8	 0.7-1.0	Sweet spot
<0.5	 1.0-2.0	Too low → raise temp

Rule of Thumb: τ ≈ positive_similarity

Key Concepts Explained
Contrastive Learning

    Idea: Pull augmented views of same image together, push different images apart

    Loss: NT-Xent (Normalized Temperature-scaled Cross Entropy)

    Why: Learn invariant features without labels

Temperature (τ)

    Scales similarity scores before softmax

    Low τ → more confident predictions, sharper distribution

    High τ → flatter distribution, more balanced gradients

    Rule: τ ≈ positive_similarity

Positive vs Negative Pairs

    Positive: Different augmentations of same image (should be similar)

    Negative: Different images (should be dissimilar)

    Critical: Negative similarity must be negative for learning!

Feature Normalization

    All features should have norm = 1.0

    Without normalization, similarities are dominated by magnitude, not direction

🎓 What Makes This Project Valuable

This is NOT a success story. It's a LEARNING story.

What we gained in 3 days:
Time	What We Gained
Day 1	Understanding of contrastive learning mechanics
Day 2	Debugging infrastructure and monitoring tools
Day 3	Deep architectural insights worth months of reading

We didn't waste 3 days. We invested them in understanding.
📝 References

    SimCLR: A Simple Framework for Contrastive Learning of Visual Representations - Chen et al., 2020

    Challenging Common Assumptions in the Unsupervised Learning of Disentangled Representations - Locatello et al., 2019

    β-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework - Higgins et al., 2017

    Understanding Contrastive Learning - Wang & Isola, 2021