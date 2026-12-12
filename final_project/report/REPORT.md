# Short-Form Media Habits & Cognitive Performance: A Supervised Classification Study

**Course:** Fundamentals of Machine Learning  
**Institution:** Autonomous University of Barcelona (UAB) & IIIA-CSIC  
**Academic Year:** 2026/2026  
**Authors:** Abril Parages Ripodas *(NIU: 1789076)*, Guillem Fernández Romans *(NIU: 1794663)*  
**Pipeline Structure:** `pipeline/1_obtain_scrub_explore.ipynb` → `2_baseline_models_and_tuning.ipynb` → `3_voting_and_ablation.ipynb` → `4_global_pipeline_summary.ipynb`  
**Deliverable Type:** Final Academic Project Report (5-Page Standard)

---

## Abstract

Vertical short-form media applications (TikTok, Instagram Reels, YouTube Shorts, Snapchat Spotlight) deliver rapid video stimuli that challenge sustained attention. Across 9,000 synthetic participant records, we investigate how daily short-form usage habits combined with neuro-fatigue indicators classify cognitive decay severity across four ordinal tiers (`cognitive_decay_tier`). Starting from 19 raw columns, we construct **20 clean numeric features (`X`)**, apply an 80/20 stratified split (`RANDOM_SEED = 42`, `Train = 7,200`, `Test = 1,800`), fit `StandardScaler` strictly on Train, and guard against the **Accuracy Paradox** (`Acute` tier = `1.17%`) by optimizing **Macro F1** alongside Accuracy against a blind `DummyClassifier` sanity floor (`42.94%` Accuracy, `0.1502` Macro F1). Tuning via Cross-Validation on Train, **`LogisticRegression` (`C=100.0`)** reaches `89.72%` Accuracy (`0.8690` Macro F1), **`SVC` RBF (`C=5.0, gamma=0.01`)** reaches `89.61%` (`0.8379` Macro F1), and **`RandomForestClassifier` (`max_depth=14, min_samples_leaf=3`)** achieves **`93.06%` Accuracy and `0.9246` Macro F1** (`100%` precision and `85.7%` recall on `Acute`, with **`0/1,800`** cross-tier jump errors). Combining all three in a **`VotingClassifier`**, Soft Voting outperforms Hard Voting (`91.33%` vs `90.67%` Accuracy), though unweighted `[1, 1, 1]` voting lets the two ~`89.7%` models outvote `Random Forest` on non-linear thresholds. Finally, multicollinearity diagnostics (`C=100` vs `C=0.1`) and systematic ablation studies confirm that combining causal habits with neuro-fatigue indicators yields peak triage accuracy, while swipe pacing velocity hurts cognitive stamina more than bedtime scrolling.

---

## 1. Research Scope, Hypotheses & Data Provenance

### 1.1 Official Research Objective & Synthetic Data Declaration
> *"The aim would be to investigate the relationship between daily short-form media habits (such as screen time, swipe frequency, and bedtime scrolling) and human cognitive performance. We hypothesize that usage patterns, combined with neuro-fatigue indicators, can accurately classify an individual’s cognitive decay severity tier using supervised learning models such as Logistic Regression."*

We use the [Brain Rot: Short-Form Video & Attention Span dataset on Kaggle](https://www.kaggle.com/datasets/samartalwar/brain-rot-short-form-video-and-attention-span) (`9,000` records, `19` columns). Per the Kaggle specification:

> *"Synthesized through non-linear psychophysical differential equations calibrated against published cognitive psychology literature on media multitasking, continuous performance attention tasks (SART), and screen-induced sleep degradation."*

**Explicit Declaration:** Because this dataset is synthetic, all empirical findings, feature rankings, and classification boundaries characterize this calibrated mathematical simulation and **say nothing about real people or clinical human subjects**.

### 1.2 Selected Classification Models & Good Practices
* **Sanity Baseline:** `DummyClassifier(strategy='most_frequent')` to quantify the minimum floor without using `X`.
* **1. Logistic Regression:** L2-regularized multi-class linear probabilistic classifier.
* **2. Support Vector Machine (`SVC` RBF):** Non-linear radial margin classifier (`probability=True` enabled for Soft Voting).
* **3. Random Forest Classifier:** 100-tree entropy ensemble with depth/leaf regularization + Gini/Entropy feature importances.
* **4. Voting Classifier Ensemble:** Hard Voting vs Soft Voting combining all three tuned base model families.

---

## 2. Data Preparation (`19` Raw Columns → `20` Inputs `X` + `2` Targets `Y`) & Exploration

### 2.1 Hygiene, Exclusions & Leakage Prevention (Notebook 1)
* **Missing & Duplicate Audit:** `0` missing values and `0` duplicate `participant_id` values across `9,000` rows.
* **Columns Excluded from `X` (`3`):** `participant_id` (unique ID), `sustained_attention_span_sec` ($r = 0.999999$ with `attention_retention_pct`, excluded to prevent **target leakage**), and `bedtime_scroll_min` (replaced by `bedtime_scroll_hours` to avoid exact linear redundancy).
* **Engineered Features Added (`3`):** `daily_estimated_swipes = swipes_per_minute * (daily_short_form_hours * 60)`, `bedtime_scroll_hours = bedtime_scroll_min / 60`, and `short_form_ratio = daily_short_form_hours / (total_screen_time_hours + 1e-5)`.
* **One-Hot Encoding (`pd.get_dummies(..., drop_first=True, dtype=int)` → `5` binary columns):** `primary_platform` (`Snapchat Spotlight`, `TikTok`, `YouTube Shorts`; ref: `Instagram Reels`) and `gender` (`Male`, `Non-Binary`; ref: `Female`).
* **Final Input Matrix `X` (`20` features):** `12` original numeric + `3` engineered + `5` binary dummies exported cleanly to `data/cleaned_engineered_data.csv` before an early `80/20` stratified split (`Train = 7,200`, `Test = 1,800`) and `StandardScaler` fit on **Train only**.

### 2.2 Exploratory Findings Guiding Model Design (Notebook 1)
* **Class Imbalance & Accuracy Paradox Guard:** Target classes are `Normal / Intact Focus` (`42.92%`, `3,863`), `Mild Attentional Strain` (`40.86%`, `3,677`), `Severe Focus Fragmentation` (`15.06%`, `1,355`), and `Acute Brain Rot / Executive Burnout` (`1.17%`, `105` — only `21` cases in Test). Evaluating with **`Macro F1`** prevents high accuracy on `Normal`/`Mild` from masking failures on `Acute`.
* **Outlier Policy (`1.5 * IQR`):** Extreme heavy-usage values (`swipes_per_minute`: `8.07%`, `daily_short_form_hours`: `2.71%`) are retained intentionally as genuine severe-burnout profiles.
* **Platform Pacing Gap:** Daily watch hours are virtually identical across platforms (`3.15–3.25 h/day`), yet mean retention drops from **YouTube Shorts (`64.17%`, `4.09 swipes/min`)** and **Instagram Reels (`59.26%`, `5.73/min`)** to **TikTok (`52.35%`, `7.67/min`)** and **Snapchat Spotlight (`49.24%`, `9.16/min`)**, confirming swipe velocity drives cognitive decay.
* **Correlation & Multicollinearity (`16 × 16` Matrix):** Strongest negative correlations with `attention_retention_pct` are `task_switch_latency_sec` ($-0.89$), `dopamine_burnout_index` ($-0.87$), and our engineered `daily_estimated_swipes` ($-0.86$), while `age` is near-neutral ($+0.06$). High internal collinearity ($r = 0.90–0.95$) among `daily_short_form_hours`, `bedtime_scroll_hours`, `brain_fog_score`, and `dopamine_burnout_index` contrasts with `swipes_per_minute` ($r = -0.00$ with daily hours).

---

## 3. Classification Modeling, Metaparameter Tuning & Critical Appraisal (Notebooks 2 & 3)

### 3.1 Test Set Benchmark (`N = 1,800`, Tuned via CV `scoring='f1_macro'` on Train Only)

| Model | Best CV Params | Test Accuracy (%) | Test Macro F1 | Acute Precision / Recall (`21`) | Exact / Jump Errors $\ge 2$ |
|---|---|---|---|---|---|
| **Dummy Baseline (Most Freq)** | `most_frequent` | 42.94% | 0.1502 | 0.00 / 0.00 (`0/21`) | 773 / — |
| **Logistic Regression (L2)** | `C=100.0` (5-fold) | 89.72% | 0.8690 | 0.81 / 0.81 (`17/21`) | 1,615 / **0** |
| **SVM (RBF Kernel)** | `C=5.0, gamma=0.01` | 89.61% | 0.8379 | 0.76 / 0.62 (`13/21`) | 1,613 / **0** |
| **Random Forest (100 trees)** | `depth=14, leaf=3` | **93.06%** | **0.9246** | **1.00 / 0.86 (`18/21`)** | **1,675 / 0** |
| **Voting Classifier (Hard)** | `[1, 1, 1]` votes | 90.67% | 0.8851 | 0.94 / 0.76 (`16/21`) | 1,632 / **0** |
| **Voting Classifier (Soft)** | `[1, 1, 1]` probs | 91.33% | 0.8829 | 0.89 / 0.76 (`16/21`) | 1,644 / **0** |

### 3.2 Critical Appraisal — *Do Results Make Sense?*
1. **Zero Catastrophic Jump Errors (`0 / 1,800`):** Across every model, misclassifications occur strictly between adjacent ordinal tiers (`Normal ↔ Mild`, `Mild ↔ Severe`, `Severe ↔ Acute`), with `0` healthy users ever classified as `Severe` or `Acute`.
2. **Why `Random Forest` Leads & Why Unweighted `Voting` Drops Below RF:** `Random Forest` captures non-linear interaction cliffs cleanly (`93.06%` Acc, `0.9246` Macro F1, `100%` `Acute` precision). While **Soft Voting beats Hard Voting** on overall Accuracy (`91.33%` vs `90.67%`, rescuing borderline cases via probabilities), unweighted `[1, 1, 1]` Voting pairs two weaker ~`89.7%` models against one `93.06%` model, so `LogReg` + `SVM RBF` outvote `Random Forest` 2-to-1 on non-linear boundaries (`Acute` recall `18/21 → 16/21`).
3. **Multicollinearity Check (`LogReg C=100.0` vs `C=0.1`):** Weak $L_2$ regularization (`C=100.0`) allows high collinearity ($r = 0.85–0.95$) to flip weights negative (`brain_fog_score`, `short_form_ratio`), whereas strong regularization (`C=0.1`) restores coherent positive risk signs (`daily_estimated_swipes`, `dopamine_burnout_index`, `task_switch_latency_sec`) against protective `working_memory_score`.

---

## 4. Interpretability & Systematic Ablation Studies (Notebooks 2 & 3)

### 4.1 Random Forest Feature Importances (Immune to Linear Sign-Flipping)
1. `dopamine_burnout_index` (**28.70%**) · 2. `daily_estimated_swipes` (**18.58%**) · 3. `task_switch_latency_sec` (**12.46%**) · 4. `daily_short_form_hours` (**6.24%**) · 5. `brain_fog_score` (**6.13%**) · 6. `short_form_ratio` (**4.20%**) · 7. `working_memory_score` (**3.80%**).

### 4.2 Ablation Study Results (`Random Forest` vs `Soft Voting`)

| Experiment | RF Accuracy (%) | RF Macro F1 | Soft Voting Acc (%) | Soft Voting Macro F1 |
|---|---|---|---|---|
| **Full Model (`20` features)** | **93.06%** | **0.9246** | **91.33%** | 0.8829 |
| **Causal Habits Only (`16` features)** | 87.22% | 0.7938 | 86.78% | 0.8279 |
| **Neuro-Fatigue Metrics Only (`4`)** | 89.83% | 0.8847 | 90.39% | **0.9091** |
| **Without Bedtime Scroll** | 92.83% | 0.9151 | 91.33% | 0.8903 |
| **Without Swipe Velocity** | 92.11% | **0.9093** | 91.39% | 0.8971 |

**Key Insights:**
1. **Habit + Fatigue Synergism:** Behavioral habits alone reach `87.22%` Acc (`0.7938` RF F1; `0.8279` Soft Voting F1), while adding the 4 neuro-fatigue scores lifts RF Macro F1 by **`+0.1308`** (`0.9246`).
2. **Low-Collinearity Rescue for `Soft Voting`:** On `Fatigue Metrics Only (4)`, removing collinear habit predictors lets **Soft Voting outperform Random Forest (`0.9091` vs `0.8847` F1)**.
3. **Swipe Velocity > Bedtime Scroll:** Removing `Swipe Velocity` drops RF Macro F1 more (`-0.0153`) than removing `Bedtime Scroll` (`-0.0095`, which already correlates at $r=0.95$ with daily hours).

---

## 5. Conclusions
Across our 4-stage pipeline, we validated our classification hypothesis cleanly (`Dummy` `0.1502` → `LogisticRegression` `0.8690` → `Voting Soft/Hard` `0.8829–0.8851` → **`Random Forest` `0.9246` Macro F1** / `93.06%` Acc), uncovered multicollinearity sign-flipping in weakly regularized linear weights, and proved experimentally that swipe pacing velocity drives simulated attention decay beyond gross watch hours.
