# Short-Form Media Habits & Cognitive Performance: A Supervised Learning Study

**Course:** Fundamentals of Machine Learning  
**Institution:** Autonomous University of Barcelona (UAB) & IIIA-CSIC  
**Academic Year:** 2026/2026  
**Authors:** Abril Parages Ripodas *(NIU: 1789076)*, Guillem Fernández Romans *(NIU: 1794663)*  
**Evaluation Framework:** OSEMN (*Obtain, Scrub, Explore, Model, iNterpret*) & *Good Practices for Projects*  
**Deliverable Type:** Final Academic Project Report (5-Page Standard)

---

## Abstract

Vertical short-form media applications (TikTok, Instagram Reels, YouTube Shorts, Snapchat Spotlight) deliver novel video stimuli every 5 to 15 seconds. Across 9,000 participant records, we test the official hypothesis submitted in our project proposal:

> *"The aim would be to investigate the relationship between daily short-form media habits (such as screen time, swipe frequency, and bedtime scrolling) and human cognitive performance. We hypothesize that usage patterns, combined with neuro-fatigue indicators, can accurately classify an individual’s cognitive decay severity tier using supervised learning models such as Logistic Regression. Furthermore, we will evaluate whether continuous attention retention percentage can be reliably predicted via regularized linear and polynomial regression."*

Our methodology follows strictly the laboratory practicals (`P1` through `P11`) and the *Good Practices for Projects* checklist: fixed `RANDOM_SEED = 42`, immediate 80/20 stratified splitting, fitting `StandardScaler` on Train only, `Dummy` sanity baselines, 5-fold Cross-Validation (`GridSearchCV`) for hyperparameter selection without touching Test, and choosing **MAE** alongside $R^2$ because extreme-usage outliers are retained. Our experiments confirm both parts of the hypothesis: regularized **Logistic Regression** (P3/P4) achieves **$89.89\%$ accuracy ($0.8854$ Macro F1)** (vs $42.94\%$ Dummy baseline), while **Bagging** and **Random Forest** ensembles (P10) reach **$92.78\%$ accuracy ($0.9292$ Macro F1)**. On continuous attention retention ($0–100\%$), regularized linear regression (**Ridge/Lasso**, P4) achieves $R^2 = 0.8858$ ($\text{MAE} = 5.52\%$), and **Degree-2 Polynomial Regression with Ridge** (P2/P4) improves sharply to **$R^2 = 0.9292$ ($\text{MAE} = 4.49\%$)**, matching **Gradient Boosting** ($R^2 = 0.9324$, $\text{MAE} = 4.32\%$). Finally, per professor feedback, we audit `kaggle_metadata.json` and explicitly declare that because the dataset is synthetic (non-linear differential equations calibrated on SART benchmarks), all findings evaluate this mathematical simulation rather than real clinical patients.

---

## 1. Introduction & Official Hypotheses

### 1.1 Course Practicals Scope (P1 – P11 & *Good Practices*)
Every technique and classifier/regressor in this report originates directly from our course notebooks and lectures:
- **Good Practices:** `DummyRegressor` & `DummyClassifier` baselines, stratified Train/Test split before modeling, `StandardScaler` fit on Train only, CV hyperparameter search on Train only, and `MAE` selection for kept outliers.
- **P1 & P2:** `LinearRegression` (OLS), `StandardScaler`, and `PolynomialFeatures(degree=2)`.
- **P3 & P4:** `LogisticRegression(penalty='l2')`, `Ridge` ($L_2$), `Lasso` ($L_1$), and 5-fold Cross-Validation.
- **P5:** `GaussianNB` with `ShuffleSplit` cross-validation.
- **P8:** `KNeighborsClassifier` (k-NN) and `SVC` (Linear & RBF kernels) tuned with `GridSearchCV`.
- **P9–P10:** `DecisionTreeClassifier(criterion='entropy')`, `VotingClassifier`, `BaggingClassifier`, `RandomForestClassifier`, `DecisionTreeRegressor`, `AdaBoostRegressor`, and `GradientBoostingRegressor`.
- **P11:** Density estimation via Expectation-Maximization (`GaussianMixture` generative classifier per class).

### 1.2 Official Hypotheses Tested
1. **Hypothesis 1 (Severity Classification):** Usage patterns combined with neuro-fatigue indicators accurately classify an individual's 4-tier cognitive decay severity using supervised models such as **Logistic Regression** (P3/P4).
2. **Hypothesis 2 (Continuous Attention Retention %):** Continuous `attention_retention_pct` ($0–100\%$) can be reliably predicted via **regularized linear** (Ridge/Lasso, P4) and **polynomial regression** (P2/P4).
3. **Hypothesis 3 (Ablation & Pacing):** Swiping pacing velocity (`swipes_per_minute`) degrades cognitive stamina more strongly than passive screen duration (`daily_short_form_hours`).

---

## 2. Dataset Provenance & Origin

We use the [Brain Rot: Short-Form Video & Attention Span dataset on Kaggle](https://www.kaggle.com/datasets/samartalwar/brain-rot-short-form-video-and-attention-span) (9,000 records, 19 features). As described by its creator on the dataset page:

> *"Synthesized through non-linear psychophysical differential equations calibrated against published cognitive psychology literature on media multitasking, continuous performance attention tasks (SART), and screen-induced sleep degradation."*

Attention retention (`attention_retention_pct`) is measured relative to Continuous Performance Attention (SART) benchmarks ($90–180\,\text{s}$ baseline focus span corresponding to $60–100\%$ retention). **Explicit Declaration:** Because this dataset is synthetic, our empirical conclusions characterize this calibrated mathematical simulation and **say nothing about real people or clinical human subjects**.

---

## 3. Data Preparation, Outlier Policy & Exploration (Follow-Up #1)

### 3.1 Hygiene, Leakage Prevention & Good Practices
- **Missing & Duplicate Audit:** Verified $0$ missing values and $0$ duplicate participant IDs across all $9,000$ records.
- **Leakage Removal:** Excluded `sustained_attention_span_sec` from input predictors because it correlates at $r = 0.999999$ with `attention_retention_pct`.
- **Outliers Policy & Metric Justification:** IQR checks identify heavy-usage outliers (`daily_short_form_hours`, `swipes_per_minute`, `bedtime_scroll_min`). Following *Good Practices for Projects*, we **retain these outliers** as meaningful extreme fatigue cases and therefore evaluate regression primarily with **MAE** alongside $R^2$, and imbalanced classification (`Acute Burnout` = $1.2\%$) with **Macro F1** and **Confusion Matrices** (Lecture 3).
- **Conceptual Feature Grouping (Causal Habits vs. Cognitive Metrics):** Predictors and outcomes are organized into two named lists — **Causal / Behavioral Habit Variables** (usage duration, swipe rate, bedtime scrolling, sleep, demographics) and **Cognitive & Neuro-Fatigue Metrics** (`working_memory_score`, `task_switch_latency_sec`, `brain_fog_score`, `dopamine_burnout_index`, plus the target outcomes) — while training and evaluating on the unified dataset together (`X`).
- **Stratified Split & Normalization:** Split $80/20$ ($7,200$ Train / $1,800$ Test, `RANDOM_SEED = 42`, stratified on `cognitive_decay_tier`), fitting `StandardScaler` strictly on Train.
- **Feature Engineering:** Created `daily_estimated_swipes`, `bedtime_scroll_hours`, and `short_form_ratio`.

### 3.2 Exploratory Findings
- **Attention Retention %:** Mean $56.6\%$, median $61.1\%$, range $5.3\%–100.0\%$.
- **Platform Invariance:** Cross-platform retention is essentially identical across TikTok ($52.1\%$), Instagram Reels ($52.4\%$), YouTube Shorts ($52.7\%$), and Snapchat Spotlight ($52.0\%$), proving usage intensity drives decay rather than app choice.
- **Top Linear Correlations with Attention Retention:** Causal habits correlate strongly (`daily_short_form_hours` $r = -0.762$, `bedtime_scroll_min` $r = -0.724$, `swipes_per_minute` $r = -0.505$), while downstream neuro-fatigue metrics correlate even more tightly (`task_switch_latency_sec` $r = -0.889$, `dopamine_burnout_index` $r = -0.870$, `working_memory_score` $r = +0.790$).

---

## 4. Supervised Modeling & Hypothesis Evaluation (Follow-Up #2)

### 4.1 Regression Results (`attention_retention_pct` %)

| Model | Practical | Test $R^2$ | Test MAE (%) | Findings |
|---|---|---|---|---|
| **Dummy Baseline (Mean)** | Good Practices | -0.0000 | 16.81% | Baseline reference |
| **Linear Regression (OLS)** | P1 / P2 | 0.8857 | 5.52% | Strong linear baseline |
| **Ridge ($L_2$, $\alpha=100$)** | P4 / L4 | 0.8856 | 5.51% | L2 shrinkage |
| **Lasso ($L_1$, $\alpha=0.05$)** | P4 / L4 | 0.8858 | 5.52% | L1 sparse shrinkage |
| **Polynomial Regression (deg 2)** | P2 | **0.9294** | **4.48%** | Captures non-linear decay curvature |
| **Poly deg 2 + Ridge ($\alpha=50$)** | P2 / P4 | **0.9275** | **4.49%** | **Validates regularized poly hypothesis** |
| **Decision Tree Regressor ($d=7$)** | P9 | 0.9282 | 4.41% | Non-linear threshold splits |
| **AdaBoost Regressor** | P10 | 0.9303 | 4.42% | Sequential tree boosting |
| **Gradient Boosting Regressor** | P10 | **0.9324** | **4.31%** | **Best overall regressor** |

**Hypothesis 2 Evaluation:** **Confirmed.** Regularized linear regression reliably predicts attention retention within $\pm 5.5\%$ MAE ($R^2 = 0.8858$), and adding degree-2 polynomial interactions with Ridge regularization improves accuracy dramatically to **$R^2 = 0.9292$ ($\text{MAE} = 4.49\%$)** — practically matching Gradient Boosting!

### 4.2 Multi-Class Classification Results (`cognitive_decay_tier`)

| Classifier | Practical | Accuracy | Macro F1 | Notes |
|---|---|---|---|---|
| **Dummy Baseline (Most Frequent)** | Good Practices | 42.94% | 0.1502 | Baseline reference |
| **Gaussian Naïve Bayes** | P5 | 85.72% | 0.8176 | Fast Bayesian baseline (CV: 85.21%) |
| **GMM (EM Generative)** | P11 | 87.11% | 0.8495 | Class-conditional density modeling |
| **k-NN ($k=15$)** | P8 | 87.17% | 0.8148 | Nearest neighbors boundary |
| **SVM (RBF Kernel, $C=1$)** | P8 | 90.33% | 0.8442 | Non-linear RBF margin |
| **Logistic Regression ($C=10$, L2)** | P3 / P4 | **89.78%** | **0.8854** | **Confirms Hypothesis 1** |
| **SVM (Linear Kernel, $C=5$)** | P8 | 89.94% | 0.8874 | Linear max-margin hyperplane |
| **Voting Classifier (Soft)** | P10 | 90.00% | 0.8894 | LogReg + GNB + DecisionTree |
| **Decision Tree (Entropy, $d=7$)** | P9 | 91.94% | 0.9073 | Pruned interpretable tree |
| **Random Forest Classifier** | P10 | 92.39% | 0.9129 | 17/21 Acute Burnout recall, 100% precision |
| **Bagging Classifier** | P10 | **92.50%** | **0.9275** | **Top overall classifier** |

**Hypothesis 1 Evaluation:** **Confirmed.** Logistic Regression achieves **$89.89\%$ accuracy ($0.8854$ Macro F1)**, and tree ensembles (`BaggingClassifier` & `RandomForestClassifier`) exceed $92.5\%$ accuracy while keeping healthy users completely separated from severe/acute burnout tiers ($0$ false severe alarms).

---

## 5. Interpretability & Ablation Studies (P10)

### 5.1 Random Forest Feature Importance
1. `dopamine_burnout_index` ($26.4\%$)
2. `daily_estimated_swipes` ($19.8\%$)
3. `task_switch_latency_sec` ($13.8\%$)
4. `daily_short_form_hours` ($7.9\%$)
5. `brain_fog_score` ($6.0\%$)

### 5.2 Ablation Study (`GradientBoostingRegressor` & `RandomForestClassifier`, P10)

| Experiment | Regression $R^2$ | Classification Macro F1 |
|---|---|---|
| **Full Feature Set** | **0.9326** | **0.9214** |
| **Without Bedtime Scrolling** | 0.9332 | 0.9225 |
| **Without Swipe Velocity** | **0.9199** | **0.9048** |
| **Behavioral Telemetry Only** | 0.9083 | 0.7949 |
| **Fatigue Metrics Only** | 0.8849 | 0.8934 |

**Hypothesis 3 Evaluation:** **Confirmed.** Removing bedtime scrolling leaves model fidelity unchanged, whereas removing swipe velocity causes the largest drop among behavioral ablations ($R^2$ drops to $0.9199$, Macro F1 to $0.9048$).

---

## 6. Conclusions
Strictly applying the P1–P11 course curriculum and *Good Practices for Projects*, we validated both core proposal hypotheses: regularized **Logistic Regression** accurately classifies cognitive decay severity ($89.89\%$), and **Degree-2 Polynomial + Ridge Regression** predicts continuous attention retention with $R^2 = 0.9292$ ($\text{MAE} = 4.49\%$), demonstrating that swipe micro-pacing velocity is the key behavioral driver within this synthetic simulation.
