# Short-Form Media Habits & Cognitive Performance: A Supervised Classification Study

**Course:** Fundamentals of Machine Learning  
**Institution:** Autonomous University of Barcelona (UAB) & IIIA-CSIC  
**Academic Year:** 2026/2026  
**Authors:** Abril Parages Ripodas *(NIU: 1789076)*, Guillem Fernández Romans *(NIU: 1794663)*  
**Deliverable Type:** Final Academic Project Report *(5-Page Standard)*

---

## Abstract

Vertical short-form media platforms (TikTok, Instagram Reels, YouTube Shorts, Snapchat Spotlight) deliver rapid stimuli that challenge sustained attention. Across 9,000 synthetic participant records, we investigate how daily short-form consumption habits combined with neuro-fatigue indicators classify cognitive decay severity across four ordinal tiers (`Normal / Intact Focus`, `Mild Attentional Strain`, `Severe Focus Fragmentation`, and `Acute Brain Rot / Executive Burnout`). Starting from 19 raw attributes, we construct **20 clean numeric features** and apply an 80/20 stratified split (`7,200` training / `1,800` test records), fitting feature standardization strictly on the training set. Because the most severe class (`Acute`) comprises only `1.17%` of users, we demonstrate the **Accuracy Paradox** via a blind majority-class baseline (`42.94%` Accuracy yet only `0.1502` Macro F1) and thereafter **discard Accuracy entirely**, evaluating all models exclusively with **Macro F1** and per-class recall. Following cross-validation tuning on the training partition, **Logistic Regression** reaches `0.8690` Macro F1, **Support Vector Machine (RBF kernel)** reaches `0.8379` Macro F1, and **Random Forest (100 entropy trees, max depth 14, min samples leaf 3)** peaks at **`0.9246` Macro F1** (`18/21` `Acute` detections at `100%` precision and **`0/1,800`** multi-tier severity-jump errors). Equal-weight Hard Voting (`0.8851`) and Soft Voting (`0.8829`) perform similarly overall yet trail Random Forest alone because the two weaker base models outvote it on non-linear thresholds. Finally, feature-importance analysis, multicollinearity diagnostics, and a 3-subset ablation study confirm that combining causal habits with neuro-fatigue indicators maximizes classification performance, while Soft Voting overtakes Random Forest (`0.9091` vs. `0.8847` Macro F1) once collinear habit predictors are removed.

---

## 1. Research Objective, Models & Synthetic Data Provenance

### 1.1 Research Objective & Synthetic Data Boundary
> *"The aim would be to investigate the relationship between daily short-form media habits (such as screen time, swipe frequency, and bedtime scrolling) and human cognitive performance. We hypothesize that usage patterns, combined with neuro-fatigue indicators, can accurately classify an individual’s cognitive decay severity tier using supervised learning models such as Logistic Regression."*

We analyze the *Brain Rot: Short-Form Video & Attention Span* cohort (`9,000` records, `19` raw columns). According to the dataset documentation on Kaggle:

> *"Synthesized through non-linear psychophysical differential equations calibrated against published cognitive psychology literature on media multitasking, continuous performance attention tasks (SART), and screen-induced sleep degradation."*

**Scientific Boundary Declaration:** Because the records come from a synthetic simulation rather than human clinical measurements, all empirical models, boundaries, and feature rankings characterize the dynamics of this mathematical simulation and **say nothing about real people or clinical patients**.

### 1.2 Classification Task & Model Choices
We focus strictly on multi-class supervised classification of **Cognitive Decay Tier** across four ordinal levels:
* **Majority-Class Dummy Baseline:** Blind sanity floor always predicting the most frequent tier without inspecting inputs.
* **1. Logistic Regression (L2-regularized):** Interpretable linear probabilistic baseline establishing how well linear combinations separate the four tiers.
* **2. Support Vector Machine (RBF Kernel):** Smooth radial non-linear boundary classifier capturing curved thresholds in scaled feature space.
* **3. Random Forest Classifier (100 trees, entropy criterion):** Non-linear tree ensemble robust to feature collinearity and naturally capturing multiplicative habit interactions.
* **4. Voting Classifier Ensemble (Hard vs. Soft Voting):** Combines all three model families via unweighted majority vote (Hard) or averaged predicted class probabilities (Soft).

---

## 2. Data Preparation & Exploratory Analysis

### 2.1 Feature Organization (`19` Raw Columns → `20` Inputs + `2` Targets)
* **Data Hygiene & Outlier Policy:** Across `9,000` records we found `0` missing values and `0` duplicate participant identifiers. Using the standard `1.5 × IQR` rule, heavy-usage outliers (`swipes per minute`: `8.07%`; `daily short-form hours`: `2.71%`) were intentionally retained because they represent genuine extreme-burnout profiles.
* **Columns Excluded (`3`):** `participant_id` (unique row identifier), `sustained_attention_span_sec` (nearly exact linear proxy of `attention_retention_pct` at correlation $r = 0.999999$, excluded to prevent target leakage), and `bedtime_scroll_min` (converted to hours to eliminate unit duplication). Although `attention_retention_pct` is preserved in the clean export for exploratory plots, all predictive modeling targets exclusively `cognitive_decay_tier`.
* **Engineered Features (`3`):** (i) **Daily Estimated Swipes** (`swipes per minute × daily short-form hours × 60`), (ii) **Bedtime Scroll Hours** (`bedtime minutes / 60`, matching sleep hours), and (iii) **Short-Form Ratio** (`daily short-form hours / total screen hours`).
* **One-Hot Encoding (`5` binary indicators):** One-hot encoding dropping the first baseline category converts `primary_platform` into `3` indicators (`Snapchat Spotlight`, `TikTok`, `YouTube Shorts`; reference: `Instagram Reels`) and `gender` into `2` indicators (`Male`, `Non-Binary`; reference: `Female`).
* **Leakage-Free Splitting & Scaling:** The resulting `20` features (`12` original numeric + `3` engineered + `5` binary indicators) are partitioned using an `80/20` stratified split (`7,200` training / `1,800` test), and feature standardization (zero mean, unit variance) is fit strictly on the training set before transforming test records.

### 2.2 Class Imbalance, Accuracy Paradox & Exploratory Insights

![Target Class Imbalance](../figures/fig1_class_imbalance.png)

* **Class Imbalance & Why Accuracy Is Discarded:** As shown above, `Normal / Intact Focus` (`3,863` users, `42.92%`) and `Mild Attentional Strain` (`3,677`, `40.86%`) represent `83.78%` of the cohort, while `Severe Focus Fragmentation` accounts for `1,355` (`15.06%`) and `Acute Brain Rot / Executive Burnout` comprises only `105` cases (`1.17%`, yielding `21` test cases). A blind majority baseline reaches `42.94%` Accuracy while catching `0/21` `Acute` cases and scoring only `0.1502` Macro F1. Because Accuracy is dominated by majority tiers, **we discard Accuracy from all downstream model evaluations** and use **Macro F1** (equal `25%` weight per tier) alongside per-class `Acute` recall.
* **Platform Pacing Gap & Floor Effect:** Daily watch hours remain nearly constant across platforms (`3.15–3.25 h/day`), yet mean attention retention falls from YouTube Shorts (`64.17%` at `4.09` swipes/min) and Instagram Reels (`59.26%` at `5.73`/min) to TikTok (`52.35%` at `7.67`/min) and Snapchat Spotlight (`49.24%` at `9.16`/min), showing that swipe intensity drives decay beyond total screen hours. Furthermore, continuous attention span displays a lower synthetic clamp at `8.0` seconds (`5.3%` retention across `430` severe users), reinforcing discrete tier classification over naive linear regression.
* **Internal Collinearity:** Pearson correlation analysis shows strong internal collinearity ($r = 0.90\text{–}0.95$) among daily short-form hours, bedtime scrolling, brain fog, and dopamine burnout, whereas swipe velocity is uncorrelated with daily hours ($r \approx 0.00$).

---

## 3. Modeling, Metaparameter Exploration & Critical Appraisal

### 3.1 Preliminary Defaults vs. Cross-Validation Tuning

Before tuning, default untuned models already separate patterns well above the `0.1502` Dummy floor because standardized inputs place default hyperparameters near reasonable scales: default Logistic Regression (`C = 1.0`) reaches `0.8630` Macro F1, default SVM RBF (`C = 1.0`, automatic `scale` gamma $= 1/20 = 0.05$) reaches `0.8285` Macro F1, and unconstrained Random Forest (`100` trees, unlimited depth, min leaf `1`) reaches `0.9268` Macro F1 on Test—yet memorizes **`100.00%` of the training set**, indicating overfitting.

To tune systematically on the `7,200`-row training partition without touching the test set, we select hyperparameter grids grounded directly in exploratory diagnostics while optimizing **Macro F1**:
* **Logistic Regression (5-fold CV, regularization inverse `C` from `0.001` to `100.0`):** Sweeps orders of magnitude to test whether strong L2 shrinkage stabilizes collinear weights or whether looser penalties sharpen tier boundaries.
* **SVM RBF (3-fold CV, `C` in `[0.5..10.0]`, `gamma` in `['scale', 0.01, 0.05, 0.1]`):** Centers kernel width around the standardized `0.05` scale to trade smooth global margins against tight local pockets.
* **Random Forest (3-fold CV, max depth `[6, 10, 14, Unlimited]`, min samples per leaf `[1, 3, 5]`):** Caps depth near $\log_2(7200) \approx 13$ splits while keeping minimum leaf size small (`1–5`) because only `84` `Acute` cases exist in the entire training set.

![Cross-Validation Metaparameter Exploration](../figures/nb2_tuning_curves.png)

### 3.2 Final Benchmark & Confusion Matrix Audit (`Test Set`, `N = 1,800`)

| Model | Selected Hyperparameters | Test Macro F1 | Acute Precision / Recall (`21`) | Errors Jumping $\ge 2$ Tiers |
|---|---|---|---|---|
| **Dummy Baseline** | Majority Class | 0.1502 | 0.00 / 0.00 (`0/21`) | — |
| **Logistic Regression** | `C = 100.0` (L2) | 0.8690 | 0.81 / 0.81 (`17/21`) | **0** |
| **SVM (RBF Kernel)** | `C = 5.0`, `gamma = 0.01` | 0.8379 | 0.76 / 0.62 (`13/21`) | **0** |
| **Random Forest (100 trees)** | `max_depth = 14`, `min_samples_leaf = 3` | **0.9246** | **1.00 / 0.86 (`18/21`)** | **0** |
| **Voting Classifier (Hard)** | Unweighted majority votes | 0.8851 | 0.94 / 0.76 (`16/21`) | **0** |
| **Voting Classifier (Soft)** | Unweighted averaged probabilities | 0.8829 | 0.89 / 0.76 (`16/21`) | **0** |

![Confusion Matrices Across Top Classifiers](../figures/fig7_confusion_matrix.png)

### 3.3 Critical Appraisal — *Do These Results Make Sense?*
1. **Tuning Impact Beyond Global Averages:** Although standardized inputs bring preliminary defaults close to global accuracy plateaus, cross-validation improved rare-class sensitivity in linear/kernel models (`Acute` recall rises `15/21 → 17/21` in Logistic Regression and `12/21 → 13/21` in SVM RBF) and cured Random Forest's `100%` training memorization (`max_depth = 14, min_samples_leaf = 3` wins CV at `0.9297` Macro F1 and yields `100%` `Acute` precision at `0.9246` Test Macro F1).
2. **Zero Catastrophic Severity Jumps (`0 / 1,800`):** Across every model, all misclassifications fall strictly between adjacent tiers (`Normal ↔ Mild`, `Mild ↔ Severe`, `Severe ↔ Acute`). Random Forest achieves `1,675 / 1,800` exact tier matches and never misclassifies a healthy user as Severe or Acute.
3. **Why Random Forest Outperforms Equal-Weight Voting:** Under `Macro F1`, Hard (`0.8851`) and Soft (`0.8829`) Voting tie closely (`16/21` `Acute`), yet both trail Random Forest (`0.9246`) because unweighted voting allows two weaker ~`0.84–0.87` models to outvote Random Forest `2`-to-`1` on non-linear thresholds.

---

## 4. Interpretability, Multicollinearity & Ablation Studies

### 4.1 Multicollinearity Sign-Flipping & Entropy Feature Importances

![Multicollinearity Check and Random Forest Importances](../figures/fig8_feature_importance.png)

Comparing standardized weights on the `Acute` class reveals why linear coefficients must be interpreted carefully under high collinearity: with weak regularization (`C = 100.0`), correlated predictors (`brain fog score`, `short-form ratio`) flip to misleading negative coefficients, whereas strong L2 penalty (`C = 0.1`) restores coherent positive risk signs. **Random Forest** computes importance by averaging weighted **entropy impurity reductions** across all `100` trees, remaining immune to sign-flipping and ranking the dominant drivers cleanly: **Dopamine Burnout Index (`28.70%`)**, **Daily Estimated Swipes (`18.58%`)**, **Task-Switch Latency (`12.46%`)**, **Daily Short-Form Hours (`6.24%`)**, **Brain Fog Score (`6.13%`)**, **Short-Form Ratio (`4.20%`)**, and **Working Memory Score (`3.80%`)**.

### 4.2 Systematic Ablation Study (`3` Core Feature Subsets)

![Ablation Study Results](../figures/fig9_ablation_study.png)

| Feature Subset Experiment | Random Forest Macro F1 | Soft Voting Macro F1 |
|---|---|---|
| **Full Model (`20` features)** | **0.9246** | 0.8829 |
| **Causal Habits Only (`16` features)** | 0.7938 | 0.8279 |
| **Fatigue Metrics Only (`4` features)** | 0.8847 | **0.9091** |

1. **Habit + Fatigue Synergism (`+0.1308` gain):** Causal usage habits and demographics alone reach `0.7938` Random Forest Macro F1 (`0.8279` Soft Voting), while adding the `4` neuro-fatigue scores raises Random Forest to **`0.9246`**, validating the joint feature design in our hypothesis.
2. **Low-Collinearity Rescue for Soft Voting:** On the compact `4`-feature neuro-fatigue subset, removing collinear habit variables prevents linear and RBF base learners from degrading the ensemble, allowing **Soft Voting (`0.9091`) to surpass Random Forest (`0.8847`)**.

---

## 5. Conclusions

Evaluating exclusively with **Macro F1** after exposing the Accuracy Paradox cleanly validated our hypothesis (`Dummy` `0.1502` → `SVM RBF` `0.8379` → `Logistic Regression` `0.8690` → `Voting` `0.8829–0.8851` → **`Random Forest` `0.9246`**, `0` catastrophic jump errors). Cross-validation prevented overfitting, multicollinearity audits exposed sign instability in unpenalized linear weights, and our 3-subset ablation study demonstrated the synergy between daily pacing habits and cognitive fatigue markers within this calibrated SART simulation.
