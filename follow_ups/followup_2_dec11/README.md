# Follow-Up #2: Baseline Modeling, Metaparameter Tuning & Critical Appraisal (Dec 11)

**Course:** Fundamentals of Machine Learning (UAB)  
**Authors:** Abril Parages Ripodas *(NIU: 1789076)*, Guillem Fernández Romans *(NIU: 1794663)*  
**Date:** December 11, 2026  
**Scope of This Deliverable:** Multi-class classification of `cognitive_decay_tier` (`4` tiers) implemented **up to Support Vector Machines (included)** across all 4 Follow-Up #2 checkpoints. Final ensemble methods (`RandomForestClassifier`, `VotingClassifier` soft vs hard) and full ablation studies are scoped for the **Final Conclusions Notebook**.

---

## 1. Classification Hypothesis Evaluated
> *"We hypothesize that usage patterns, combined with neuro-fatigue indicators, can accurately classify an individual’s cognitive decay severity tier (`cognitive_decay_tier`) using supervised learning models such as Logistic Regression."*  
> *(Synthetic dataset note: per Kaggle provenance, data was synthesized via calibrated SART differential equations; findings describe this mathematical simulation rather than living clinical subjects.)*

---

## 2. Compliance with All 4 Follow-Up #2 Teacher Checkpoints

### Checkpoint 1: Preliminary Model Implementation & Baseline Results
We established a `DummyClassifier(strategy='most_frequent')` baseline (`42.94%` Accuracy, `0.1502` Macro F1) on the held-out 20% stratified test set (`N = 1,800`, `20` standardized features fit on Train only, `RANDOM_SEED = 42`) to guard against the **Accuracy Paradox** on the `1.17%` `Acute` minority tier, then trained untuned defaults (`C=1.0`):
* **Logistic Regression (`C=1.0`, `P3`):** `89.39%` Accuracy | `0.8621` Macro F1
* **SVM Linear (`C=1.0`, `P8`):** `89.50%` Accuracy | `0.8753` Macro F1
* **SVM RBF (`C=1.0`, `P8`):** `89.44%` Accuracy | `0.8285` Macro F1

### Checkpoint 2: Metaparameter Exploration (Strictly on Train via CV, `scoring='f1_macro'`)
* **Logistic Regression (`P4`):** 5-fold CV curve across $C \in [0.001, 100.0]$ selected $C = 100.0$ (CV Macro F1 `0.9086` → Test `89.72%` Accuracy, `0.8690` Macro F1).
* **SVM Linear (`P8`):** 3-fold `GridSearchCV` across $C \in [0.1, 10.0]$ selected **$C = 5.0$** (CV Macro F1 `0.9052` → Test **`89.94%` Accuracy, `0.8874` Macro F1**).
* **SVM RBF (`P8`):** 3-fold `GridSearchCV` across $C \in [0.5, 10.0]$ and $\gamma \in [\text{'scale'}, 0.01, 0.05, 0.1]$ selected $C = 5.0, \gamma = 0.01$ (CV Macro F1 `0.8739` → Test `89.61%` Accuracy, `0.8379` Macro F1).

### Checkpoint 3: Critical Analysis & Appraisal — *Do Our Results Make Sense?*
* **Ordinal Safety (`0` Catastrophic Errors):** Across all three tuned models, **`0 / 1,800`** errors jump two or more tiers (`1,615/1,800` exact for LogReg, **`1,619/1,800` exact for SVM Linear**, `1,613/1,800` exact for SVM RBF). Every mistake occurs strictly between neighboring tiers.
* **Why `SVM Linear` Beats `SVM RBF` on `Macro F1` (`0.8874` vs `0.8379`):** `SVM Linear` recovers `18/21` `Acute` cases (`0.90` precision, `0.86` recall) and `LogisticRegression` recovers `17/21` (`0.81` F1), whereas `SVM RBF` drops to `13/21` (`0.62` recall) as RBF margins tighten around dense majority tiers.
* **Multicollinearity Check in `LogisticRegression` Weights (`C=100.0` vs `C=0.1`):** Weak regularization (`C=100.0`) flips signs on correlated predictors (`short_form_ratio`, `brain_fog_score`) due to the $r = 0.85–0.95$ collinearity observed in Follow-Up #1; stronger $L_2$ (`C=0.1`) restores coherent positive risk signs (`daily_estimated_swipes`, `dopamine_burnout_index`, `task_switch_latency_sec`) vs protective `working_memory_score`.

### Checkpoint 4: Decision on Further Experiments (Final Conclusions Notebook)
Our analysis justifies adding three targeted experiments in the **Final Conclusions Notebook**:
1. **`RandomForestClassifier` (`P10`, 100 trees):** Captures non-linear threshold drops cleanly and provides impurity-based **Feature Importance** immune to linear coefficient sign-flipping.
2. **`VotingClassifier` (Soft vs Hard Voting):** Tests whether probability averaging (Soft) outperforms majority label voting (Hard) across `LogisticRegression` + `SVC(probability=True)` + `RandomForest` on boundary and `Acute` cases.
3. **Systematic Ablation Studies:** Evaluates `Full 20` vs `Causal Habits Only (16)` vs `Neuro-Fatigue Only (4)` and `Without Swipe Velocity` vs `Without Bedtime Scroll` to prove true behavioral drivers.

---

## 3. Benchmark Table (Follow-Up #2: Up to SVM Included)

| Model | Practical | Test Accuracy (%) | Test Macro F1 | Acute Recall (`21` cases) |
|---|---|---|---|---|
| **Dummy Baseline (Most Freq)** | Good Practices | 42.94% | 0.1502 | 0 / 21 (0%) |
| **Logistic Regression (`C=100.0`)** | P3 / P4 | 89.72% | 0.8690 | 17 / 21 (81%) |
| **SVM Linear (`C=5.0`)** | P8 | **89.94%** | **0.8874** | **18 / 21 (86%)** |
| **SVM RBF (`C=5.0, gamma=0.01`)** | P8 | 89.61% | 0.8379 | 13 / 21 (62%) |

---

## 4. Standalone Deliverables in this Folder
* `followup_2_modeling_and_interpretation.ipynb`: Executed notebook covering all 4 Follow-Up #2 checkpoints up to SVM.
* `data/`: `kaggle_data.csv`, `kaggle_metadata.json`, `cleaned_engineered_data.csv`.
* `figures/`: `fig6_metaparameter_tuning.png`, `fig7_logreg_vs_svm_confusion.png`, `fig8_logreg_weights.png`.
* `requirements.txt`: Python dependencies for standalone execution.
