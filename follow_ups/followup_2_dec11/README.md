# Follow-Up #2: Model & iNterpret (Dec 11)

**Course:** Fundamentals of Machine Learning (UAB)  
**Authors:** Abril Parages Ripodas *(NIU: 1789076)*, Guillem Fernández Romans *(NIU: 1794663)*  
**Date:** December 11, 2026  
**Milestone Scope:** OSEMN Framework — Phases 4 (Model) and 5 (iNterpret)  

---

## 1. Project Goal & Testing the Official Hypothesis

In this milestone, we directly test the two-fold hypothesis submitted to the professors using strictly the algorithms practiced in `P1`–`P11` and the protocol from *Good Practices for Projects.pdf*:
> *"The aim would be to investigate the relationship between daily short-form media habits (such as screen time, swipe frequency, and bedtime scrolling) and human cognitive performance.*  
> *We hypothesize that usage patterns, combined with neuro-fatigue indicators, can accurately classify an individual’s cognitive decay severity tier using supervised learning models such as Logistic Regression. Furthermore, we will evaluate whether continuous attention retention percentage can be reliably predicted via regularized linear and polynomial regression."*

---

## 2. Compliance with Teacher Follow-Up #2 Specifications

### Point 1: Model Implementation & Preliminary Results
Following *Good Practices for Projects*, we first established `DummyRegressor` ($R^2 = 0.0000$, $\text{MAE} = 16.81\%$) and `DummyClassifier` ($42.94\%$ accuracy, $0.1502$ Macro F1) baselines on the untouched 20% stratified holdout set ($N = 1,800$, `RANDOM_SEED = 42`):
* **Testing Hypothesis Part 1 (Classification via Logistic Regression - P3/P4):**
  * **Logistic Regression ($C=10$, L2) [P3/P4]:** Achieved **89.89% test accuracy** and **0.8860 Macro F1**, confirming that behavioral habits and neuro-fatigue markers reliably classify cognitive decay tiers (more than doubling the Dummy baseline).
  * **Classroom Extensions (P8–P11):** Decision Tree ($91.94\%$), Random Forest ($92.56\%$), and Bagging Classifier (**92.78% accuracy, 0.9292 Macro F1**) provide further non-linear gains.
* **Testing Hypothesis Part 2 (Attention Retention % via Regularized Linear & Poly Regression - P1/P2/P4):**
  * **Linear Regression (OLS) [P1/P2]:** $R^2 = 0.8857$, $\text{MAE} = 5.52\%$.
  * **Ridge ($L_2$, $\alpha=100$) [P4]:** $R^2 = 0.8856$, $\text{MAE} = 5.51\%$.
  * **Lasso ($L_1$, $\alpha=0.05$) [P4]:** $R^2 = 0.8858$, $\text{MAE} = 5.52\%$.
  * **Polynomial Regression (deg 2) [P2]:** **$R^2 = 0.9294$, $\text{MAE} = 4.48\%$**.
  * **Poly deg 2 + Ridge ($\alpha=50$) [P2/P4]:** **$R^2 = 0.9291$, $\text{MAE} = 4.49\%$**.
  * **Gradient Boosting Regressor [P10]:** **$R^2 = 0.9323$, $\text{MAE} = 4.32\%$**.
  * **Conclusion on Hypothesis 2:** Continuous attention retention percentage is reliably predicted by regularized linear regression ($\text{MAE} \approx 5.5\%$), and adding degree-2 polynomial interaction terms cuts error down to **$4.48\%$**, matching ensemble methods.

---

### Point 2: Metaparameter Exploration (Strictly on Train via CV)
Following *Good Practices for Projects* and Lecture 4, all tuning was performed exclusively via Cross-Validation (`GridSearchCV`, `ShuffleSplit`) on the **7,200 Train rows** before touching Test:
1. **Regularization Strengths $\alpha$ in Ridge & Lasso (P4):**
   * Tuned linear Ridge $\alpha \in [0.01, 100]$ (best CV $\alpha=100.0$), Polynomial deg-2 Ridge $\alpha \in [1, 100]$ (best CV $\alpha=50.0$), and Lasso $\alpha \in [0.005, 0.5]$ (best CV $\alpha=0.05$).
2. **Logistic Regression Penalty $C$ (P4) & SVM Kernels (P8):**
   * Tuned `LogisticRegression(penalty='l2')` over $C \in [0.1, 1.0, 10.0]$ (best $C=10.0$), `KNeighborsClassifier` over $k \in [5, 9, 15]$ (best $k=15$), and `SVC` kernels (Linear $C=5.0$ achieved $89.94\%$, RBF $C=1.0$ achieved $89.33\%$).
3. **Tree Depth Pruning via Entropy Gain (P9):**
   * Tuned `DecisionTreeClassifier(criterion='entropy')` and `DecisionTreeRegressor` over `max_depth` $\in [3, 5, 7]$; 5-fold CV selected `max_depth = 7` ($91.94\%$ classification accuracy, $R^2 = 0.9282$ regression).

---

### Point 3: Critical Analysis & Outcome Appraisal — *Do They Make Sense?*
1. **Why does Polynomial deg-2 ($R^2 = 0.9294$) beat Linear Regression ($R^2 = 0.8857$) so strongly?**
   * Because exploratory plots showed accelerating attention collapse past ~3.5 hours/day combined with high swipe speed. Degree-2 interaction terms model the multiplicative interaction between screen hours, swipe rate, and neuro-fatigue directly, closing almost the entire gap to Gradient Boosting ($0.9323$).
2. **Does the $R^2 \approx 0.93$ make sense?**
   * Yes, per `kaggle_metadata.json`, the cohort was generated using non-linear differential equations with moderate stochastic noise.
3. **Does the Confusion Matrix make sense?**
   * Yes: in `Random Forest Classifier [P10]`, 17 out of 21 *Acute Burnout* cases are caught with **100% precision** (0 false alarms), and **0 healthy users** are misclassified as Severe or Acute.

---

### Point 4: Further Experiments & Ablation Studies (P10 Ensembles)
Using `GradientBoostingRegressor` and `RandomForestClassifier` (P10) to isolate feature contributions:
* **Full Feature Set:** Reg $R^2 = 0.9326$, Clf Macro F1 = $0.9224$.
* **Without Bedtime Scrolling:** Reg $R^2 = 0.9332$, Clf Macro F1 = $0.9225$ (negligible impact).
* **Without Swipe Velocity:** Reg $R^2$ drops to **$0.9199$**, Clf Macro F1 drops to **$0.9008$** (largest behavioral degradation).
* **Behavioral Telemetry Only:** Reg $R^2 = 0.9083$, Clf Macro F1 = $0.7907$.
* **Fatigue Metrics Only:** Reg $R^2 = 0.8849$, Clf Macro F1 = $0.8934$.
* **Takeaway:** **Swipe velocity (rapid pacing) harms sustained attention significantly more than bedtime scrolling or passive duration.**

---

## 3. Complete P1–P11 Benchmark Summary

### Regression Models (`attention_retention_pct` %)
| Model | Practical | Test $R^2$ | Test MAE (%) | Notes |
|---|---|---|---|---|
| **Dummy Baseline (Mean)** | Good Practices | -0.0000 | 16.81% | Sanity baseline |
| **Linear Regression (OLS)** | P1 / P2 | 0.8857 | 5.52% | Linear baseline |
| **Ridge ($L_2$, $\alpha=100$)** | P4 / L4 | 0.8856 | 5.51% | L2 weight shrinkage |
| **Lasso ($L_1$, $\alpha=0.05$)** | P4 / L4 | 0.8858 | 5.52% | L1 sparsity shrinkage |
| **Polynomial Regression (deg 2)** | P2 | **0.9294** | **4.48%** | Captures non-linear interactions |
| **Poly deg 2 + Ridge ($\alpha=50$)** | P2 / P4 | **0.9291** | **4.49%** | **Regularized poly hypothesis** |
| **Decision Tree Regressor ($d=7$)** | P9 | 0.9282 | 4.41% | Entropy/MSE tree splits |
| **AdaBoost Regressor** | P10 | 0.9311 | 4.39% | Sequential tree boosting |
| **Gradient Boosting Regressor** | P10 | **0.9323** | **4.32%** | **Best overall regressor** |

### Classification Models (`cognitive_decay_tier`, 4 classes)
| Classifier | Practical | Test Accuracy | Macro F1 | Notes |
|---|---|---|---|---|
| **Dummy Baseline (Most Freq)** | Good Practices | 42.94% | 0.1502 | Sanity baseline |
| **Gaussian Naïve Bayes** | P5 | 85.28% | 0.8053 | 5-split CV acc: 85.21% |
| **GMM (EM Generative per class)** | P11 | 85.72% | 0.8316 | EM density estimation |
| **k-NN ($k=15$)** | P8 | 86.94% | 0.7893 | Distance-based baseline |
| **SVM (RBF Kernel, $C=1$)** | P8 | 89.33% | 0.8279 | Non-linear kernel margin |
| **Logistic Regression ($C=10$, L2)** | P3 / P4 | **89.89%** | **0.8860** | **Primary hypothesis model** |
| **SVM (Linear Kernel, $C=5$)** | P8 | 89.94% | 0.8874 | Linear max-margin hyperplane |
| **Voting Classifier (Soft)** | P10 | 90.33% | 0.8927 | LogReg + GNB + DecisionTree |
| **Decision Tree (Entropy, $d=7$)** | P9 | 91.94% | 0.9073 | Pruned single tree |
| **Random Forest Classifier** | P10 | 92.56% | 0.9133 | Feature-subsampled ensemble |
| **Bagging Classifier** | P10 | **92.78%** | **0.9292** | **Top overall classifier** |

---

## 4. Standalone Deliverables in this Folder

This folder is **100% self-contained** and can be opened or submitted independently in VS Code / Jupyter:

* `followup_2_modeling_and_interpretation.ipynb`: Executed Jupyter notebook covering all P1–P11 models, 5-fold CV tuning curves, confusion matrices, feature importances, and ablation studies using local `data/kaggle_data.csv`.
* `data/`:
  * `kaggle_data.csv`: Raw Kaggle dataset (9,000 rows × 19 columns).
  * `kaggle_metadata.json`: Official Kaggle provenance metadata.
  * `cleaned_engineered_data.csv`: Scrubbed and engineered dataset.
* `pipeline_metrics.json`: Full JSON metrics exported from `run_experiments.py`.
* `figures/`: Milestone 2 figures (`fig6_model_benchmarks.png` through `fig9_ablation_study.png`).
* `requirements.txt`: Python package dependencies for standalone execution.
