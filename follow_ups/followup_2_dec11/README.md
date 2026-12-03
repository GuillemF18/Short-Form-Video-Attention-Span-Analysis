# Follow-Up #2: Model & iNterpret (Dec 11)

**Course:** Fundamentals of Machine Learning (UAB)  
**Authors:** Abril Parages Ripodas *(NIU: 1789076)*, Guillem Fernández Romans *(NIU: 1794663)*  
**Date:** December 11, 2026  
**Milestone Scope:** OSEMN Framework — Phases 4 (Model) and 5 (iNterpret)  

---

## 1. Project Goal & Testing the Official Hypothesis

In this milestone, we evaluate the two-fold proposal hypothesis using **5 clear, interpretable algorithms** from Practicals `P1`–`P10` and the *Good Practices for Projects* protocol:
> *"The aim would be to investigate the relationship between daily short-form media habits (such as screen time, swipe frequency, and bedtime scrolling) and human cognitive performance.*  
> *We hypothesize that usage patterns, combined with neuro-fatigue indicators, can accurately classify an individual’s cognitive decay severity tier using supervised learning models such as Logistic Regression. Furthermore, we will evaluate whether continuous attention retention percentage can be reliably predicted via regularized linear and polynomial regression."*

---

## 2. Compliance with Teacher Follow-Up #2 Specifications

### Point 1: Data Setup (`X` vs `Y`), Model Implementation & Preliminary Results
Following Milestone 1's feature preparation (**19 raw columns → 20 clean input features `X` + 2 targets `Y`**; excluding `participant_id`, `sustained_attention_span_sec` to prevent target leakage, and `bedtime_scroll_min` replaced by `bedtime_scroll_hours`; adding 3 engineered pacing/ratio features + 5 One-Hot dummies with `Instagram Reels` and `Female` as `drop_first=True` references), we first established `DummyRegressor` ($R^2 = -0.0000$, $\text{MAE} = 16.81\%$) and `DummyClassifier` ($42.94\%$ accuracy, $0.1502$ Macro F1) baselines on the held-out 20% test set ($N = 1,800$, `RANDOM_SEED = 42`):
* **Hypothesis Part 1 (`LogisticRegression`, P3/P4):** Achieved **89.78% test accuracy** and **0.8854 Macro F1**, proving that usage habits + neuro-fatigue markers classify cognitive decay severity tiers accurately. `SVM RBF` ($90.33\%$), pruned `DecisionTree` ($91.94\%$), and `RandomForest` (**92.39%**) deliver additional gains.
* **Hypothesis Part 2 (Regularized Linear & Polynomial Regression, P1/P2/P4):** Linear OLS & Ridge achieve $R^2 \approx 0.8857$ ($\text{MAE} = 5.51\%$), while **Degree-2 Polynomial + Ridge ($\alpha=50$)** reaches **$R^2 = 0.9292$ ($\text{MAE} = 4.49\%$)** — outperforming even a pruned Decision Tree Regressor ($0.9282$).

### Point 2: Metaparameter Exploration (Strictly on Train via 5-Fold CV)
* **Regularization $\alpha$ (`Ridge`, P4):** Tuned $\alpha \in [0.1, 100]$ for linear Ridge (best $\alpha=100$) and $\alpha \in [1, 500]$ for Poly deg-2 Ridge (best $\alpha=50$).
* **Logistic Regression $C$ (`P4`) & SVM Kernels (`P8`):** Tuned $C \in [0.1, 10]$ for Logistic Regression ($C=10$), Linear SVC ($C=5.0 \rightarrow 89.94\%$), and RBF SVC ($C=5.0 \rightarrow 90.33\%$).
* **Decision Tree Pruning (`max_depth`, P9):** Tuned `max_depth` $\in [3, 5, 7]$; 5-fold CV selected `max_depth = 7` ($91.94\%$ classification accuracy, $R^2 = 0.9282$ regression).

### Point 3: Critical Appraisal — *Do They Make Sense?*
* **Poly deg-2 ($R^2 = 0.9292$) vs Linear ($R^2 = 0.8857$):** Yes — attention decays non-linearly past ~3.5 hours/day, so quadratic interactions capture the steeper decline naturally.
* **High $R^2 \approx 0.93$:** Coherent with the synthetic differential equation generator from Kaggle.
* **Confusion Matrix Safety:** Random Forest catches 18/21 Acute Burnout cases (94.7% precision) and misclassifies **0 healthy users** as Severe or Acute.

### Point 4: Ablation Study (Causal Habits vs. Neuro-Fatigue Metrics)
* **Full Model (20 features):** Reg $R^2 = 0.9292$, Clf Macro F1 = $0.9129$.
* **Causal Habits Only (16 features — no fatigue test scores):** Reg $R^2 = \mathbf{0.9276}$, Clf Macro F1 = $0.8110$. *Continuous attention retention is strongly predictable from phone habits alone, whereas classifying severity tiers benefits strongly (+10.2% F1) from adding neuro-fatigue metrics.*
* **Without Bedtime Scroll:** Reg $R^2 = 0.9292$, Clf Macro F1 = $0.9214$.
* **Without Swipe Velocity:** Reg $R^2$ drops to **$0.9231$**, Clf Macro F1 drops to **$0.9027$**.

---

## 3. Benchmark Summary Tables (5 Core Algorithms + Dummy)

### Regression (`attention_retention_pct` %)
| Model | Practical | Test $R^2$ | Test MAE (%) |
|---|---|---|---|
| **Dummy Baseline (Mean)** | Good Practices | -0.0000 | 16.81% |
| **Linear Regression (OLS)** | P1 / P2 | 0.8857 | 5.52% |
| **Ridge Linear ($\alpha=100$)** | P4 | 0.8856 | 5.51% |
| **Polynomial deg 2 (OLS)** | P2 | **0.9294** | **4.48%** |
| **Poly deg 2 + Ridge ($\alpha=50$)** | P2 / P4 | **0.9292** | **4.49%** |
| **Decision Tree Regressor ($d=7$)** | P9 | 0.9282 | 4.41% |

### Classification (`cognitive_decay_tier`, 4 classes)
| Classifier | Practical | Test Accuracy | Macro F1 |
|---|---|---|---|
| **Dummy Baseline (Most Freq)** | Good Practices | 42.94% | 0.1502 |
| **Logistic Regression ($C=10$, L2)** | P3 / P4 | **89.78%** | **0.8854** |
| **SVM (Linear, $C=5$)** | P8 | 89.94% | 0.8874 |
| **SVM (RBF, $C=5$)** | P8 | 90.33% | 0.8442 |
| **Decision Tree (Entropy, $d=7$)** | P9 | 91.94% | 0.9073 |
| **Random Forest Classifier (100 trees)** | P10 | **92.39%** | **0.9129** |

---

## 4. Standalone Deliverables in this Folder

* `followup_2_modeling_and_interpretation.ipynb`: Executed Jupyter notebook implementing all 5 core models, CV curve, confusion matrices, tree visualization, feature importances, and ablation study.
* `data/`: `kaggle_data.csv`, `kaggle_metadata.json`, `cleaned_engineered_data.csv`.
* `pipeline_metrics.json`: Benchmark metrics exported from `run_experiments.py`.
* `figures/`: `fig6_model_benchmarks.png` through `fig10_decision_tree.png`.
* `requirements.txt`: Python dependencies for standalone execution.
