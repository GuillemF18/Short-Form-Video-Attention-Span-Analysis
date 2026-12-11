# Follow-Up #2: Baseline Modeling, Metaparameter Tuning & Critical Appraisal (Dec 11)

**Course:** Fundamentals of Machine Learning (UAB)  
**Authors:** Abril Parages Ripodas *(NIU: 1789076)*, Guillem Fernández Romans *(NIU: 1794663)*  
**Date:** December 11, 2026

## Models Chosen for This Deliverable vs. Final Conclusions Notebook
**Implemented in this Follow-Up #2 deliverable** (classifying `cognitive_decay_tier`, 4 tiers):
* **Sanity Baseline (*Good Practices*):** `DummyClassifier(strategy='most_frequent')`
* **Logistic Regression:** L2-regularized multi-class classifier
* **Support Vector Machine:** `SVC` with `linear` and `rbf` kernels
* **Random Forest:** 100-tree ensemble classifier (`criterion='entropy'`) + Feature Importances

**Reserved for the Final Conclusions deliverable:**
* **`VotingClassifier` (Soft vs Hard Voting):** Combines our tuned base classifiers (`LogisticRegression`, `SVC(probability=True)`, and `RandomForestClassifier`) once each model has been tuned and evaluated individually here.
* **Ablation Studies:** Systematic feature-subset experiments (`Full 20` vs `Causal Habits Only 16` vs `Neuro-Fatigue Only 4`, and `Without Swipe Velocity` vs `Without Bedtime Scroll`).

---

## 1. Classification Hypothesis Evaluated
> *"We hypothesize that usage patterns, combined with neuro-fatigue indicators, can accurately classify an individual’s cognitive decay severity tier (`cognitive_decay_tier`) using supervised learning models such as Logistic Regression."*  
> *(Synthetic dataset note: per Kaggle provenance, data was synthesized via calibrated SART differential equations; findings describe this mathematical simulation rather than living clinical subjects.)*

---

## 2. How Each Teacher Requirement Is Addressed

### Preliminary Model Implementation & Baseline Results
Loading the already-prepared dataset exported from Follow-Up #1 (`data/cleaned_engineered_data.csv`, containing the **`20` ready-to-model input features `X`** — `12` original numeric + `3` engineered + `5` one-hot binary columns — alongside the targets), we apply the stratified 80/20 split and `StandardScaler` fit on Train only (`N_test = 1,800`, `RANDOM_SEED = 42`). To guard against the **Accuracy Paradox** on the `1.17%` `Acute` minority tier, we evaluate every classifier with **`Macro F1`** and per-class metrics alongside `Accuracy`, and use `DummyClassifier(strategy='most_frequent')` as a blind **sanity floor** (`42.94%` Accuracy, `0.1502` Macro F1) exposing how much Accuracy is gained by guessing the majority class alone, before checking untuned defaults:
* **Logistic Regression (`C=1.0`):** `89.39%` Accuracy | `0.8621` Macro F1
* **SVM Linear (`C=1.0`):** `89.50%` Accuracy | `0.8753` Macro F1
* **SVM RBF (`C=1.0`):** `89.44%` Accuracy | `0.8285` Macro F1
* **Random Forest (`100 trees`, defaults):** `92.67%` Accuracy | `0.9268` Macro F1

### Metaparameter Exploration (Strictly on Train via CV, `scoring='f1_macro'`)
* **Logistic Regression:** 5-fold CV curve across $C \in [0.001, 100.0]$ selected $C = 100.0$ (CV Macro F1 `0.9086` → Test `89.72%` Accuracy, `0.8690` Macro F1).
* **SVM Linear:** 3-fold `GridSearchCV` across $C \in [0.1, 10.0]$ selected $C = 5.0$ (CV Macro F1 `0.9052` → Test `89.94%` Accuracy, `0.8874` Macro F1).
* **SVM RBF:** 3-fold `GridSearchCV` across $C \in [0.5, 10.0]$ and $\gamma \in [\text{'scale'}, 0.01, 0.05, 0.1]$ selected $C = 5.0, \gamma = 0.01$ (CV Macro F1 `0.8739` → Test `89.61%` Accuracy, `0.8379` Macro F1).
* **Random Forest:** 3-fold `GridSearchCV` across `max_depth` $\in [6, 10, 14, \text{None}]$ and `min_samples_leaf` $\in [1, 3, 5]$ selected **`max_depth = 14, min_samples_leaf = 3`** (CV Macro F1 `0.9297` → Test **`93.06%` Accuracy, `0.9246` Macro F1**).

### Critical Analysis & Appraisal — *Do Our Results Make Sense?*
* **Ordinal Safety (`0` Catastrophic Errors):** Across all tuned models, **`0 / 1,800`** errors jump two or more tiers (`1,615/1,800` exact for LogReg, `1,619/1,800` for SVM Linear, `1,613/1,800` for SVM RBF, and **`1,675/1,800` exact for Random Forest**).
* **Why `Random Forest` Leads & Why `SVM RBF` Drops `Macro F1`:** `Random Forest (depth=14, leaf=3)` reaches **`93.06%` Accuracy** and **`0.9246` Macro F1**, catching `18/21` `Acute` cases with **`100%` precision (`0.92` F1)**. Meanwhile, `SVM RBF` catches only `13/21` (`0.62` recall) because distance-based RBF margins focus around dense majority tiers.
* **Multicollinearity Check (`LogReg C=100` vs `C=0.1` vs `Random Forest`):** At weak regularization (`C=100.0`), linear collinearity ($r = 0.85–0.95$) flips correlated predictors negative (`brain_fog_score`, `short_form_ratio`). Strong $L_2$ (`C=0.1`) restores coherent risk signs, and **Random Forest Feature Importance** independently confirms the exact same key drivers (`dopamine_burnout_index` `28.70%`, `daily_estimated_swipes` `18.58%`, `task_switch_latency_sec` `12.46%`, `daily_short_form_hours` `6.24%`, `brain_fog_score` `6.13%`).

### Next Step for the Final Conclusions Notebook
With every individual classifier tuned and evaluated, the Final Conclusions notebook will combine `LogisticRegression`, `SVC(probability=True)`, and `RandomForestClassifier` into a **`VotingClassifier` (`soft` vs `hard` voting)** and run **Ablation Studies** (`Full 20` vs `Causal Habits 16` vs `Neuro-Fatigue 4`, and `Without Swipe Velocity` vs `Without Bedtime Scroll`).

---

## 3. Benchmark Table (Follow-Up #2 Chosen Models)

| Model | Test Accuracy (%) | Test Macro F1 | Acute Precision / Recall (`21` cases) |
|---|---|---|---|
| **Dummy Baseline (Most Freq)** | 42.94% | 0.1502 | 0.00 / 0.00 (0 / 21) |
| **Logistic Regression (`C=100.0`)** | 89.72% | 0.8690 | 0.81 / 0.81 (17 / 21) |
| **SVM Linear (`C=5.0`)** | 89.94% | 0.8874 | 0.90 / 0.86 (18 / 21) |
| **SVM RBF (`C=5.0, gamma=0.01`)** | 89.61% | 0.8379 | 0.76 / 0.62 (13 / 21) |
| **Random Forest (`depth=14, leaf=3`)** | **93.06%** | **0.9246** | **1.00 / 0.86 (18 / 21)** |

---

## 4. Standalone Deliverables in this Folder
* `followup_2_modeling_and_interpretation.ipynb`: Executed notebook implementing `DummyClassifier`, `LogisticRegression`, `SVC (Linear & RBF)`, and `RandomForestClassifier` + metaparameter tuning & critical appraisal.
* `data/`: `kaggle_data.csv`, `kaggle_metadata.json`, `cleaned_engineered_data.csv`.
* `figures/`: `fig6_metaparameter_tuning.png`, `fig7_confusion_matrices.png`, `fig8_weights_and_importance.png`.
* `requirements.txt`: Python dependencies for standalone execution.
