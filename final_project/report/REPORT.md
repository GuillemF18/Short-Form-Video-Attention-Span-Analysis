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

To keep our pipeline clean, interpretable, and strictly aligned with our laboratory classes (`P1`–`P10`) and *Good Practices for Projects*, we select **5 core algorithms** alongside `Dummy` sanity baselines: (1) **Regularized Linear & Polynomial Regression (`Ridge`, P1/P2/P4)**, (2) **Logistic Regression (P3/P4)**, (3) **Support Vector Machines (`SVC` Linear & RBF, P8)**, (4) **Pruned Decision Trees (P9)**, and (5) **Random Forest (P10)**. Applying an early 80/20 stratified split (`RANDOM_SEED = 42`), `StandardScaler` fitted strictly on Train, and 5-fold Cross-Validation (`GridSearchCV`) on Train only, we validate both hypotheses: **Logistic Regression** achieves **$89.78\%$ accuracy ($0.8854$ Macro F1)** (vs $42.94\%$ Dummy baseline), while **Random Forest** reaches **$92.39\%$ accuracy ($0.9129$ Macro F1)**. On continuous attention retention ($0–100\%$), **Linear Ridge** reaches $R^2 = 0.8856$ ($\text{MAE} = 5.51\%$) and **Degree-2 Polynomial + Ridge** improves to **$R^2 = 0.9292$ ($\text{MAE} = 4.49\%$)**, slightly ahead of a pruned Decision Tree Regressor ($R^2 = 0.9282$). Finally, we include an ablation comparing **causal usage habits (`16` features)** against adding **neuro-fatigue metrics (`4` indicators)**, and explicitly declare that because the Kaggle dataset is synthetic, our findings describe a mathematical simulation rather than clinical patients.

---

## 1. Introduction & 5 Selected Course Algorithms

### 1.1 Course Practicals Scope (5 Core Algorithms from P1–P10 + *Good Practices*)
- **Good Practices:** `DummyRegressor` & `DummyClassifier` baselines, early 80/20 stratified split, `StandardScaler` fitted on Train only, 5-fold CV tuning on Train only, and `MAE` metric justification for retained outliers.
1. **Regularized Linear & Polynomial Regression (`P1`, `P2`, `P4`):** `LinearRegression` (OLS), `PolynomialFeatures(degree=2)`, and `Ridge` ($L_2$) penalty.
2. **Logistic Regression (`P3`, `P4`):** L2-regularized multi-class classifier.
3. **Support Vector Machine (`P8`):** `SVC` with `linear` and `rbf` kernels tuned via `GridSearchCV`.
4. **Decision Tree (`P9`):** `DecisionTreeClassifier(criterion='entropy')` & `DecisionTreeRegressor` with depth pruning (`max_depth = 7`).
5. **Random Forest (`P10`):** `RandomForestClassifier` (100 trees) + feature importances and ablation analysis.

### 1.2 Official Hypotheses Tested
1. **Hypothesis 1 (Severity Classification):** Usage patterns combined with neuro-fatigue indicators accurately classify an individual's 4-tier cognitive decay severity using supervised models such as **Logistic Regression** (`P3`/`P4`).
2. **Hypothesis 2 (Continuous Attention Retention %):** Continuous `attention_retention_pct` ($0–100\%$) can be reliably predicted via **regularized linear** and **polynomial regression** (`P2`/`P4`).
3. **Hypothesis 3 (Causal Habits vs. Neuro-Fatigue & Pacing Velocity):** Behavioral habits alone (`16` features) strongly predict attention retention, while swipe velocity harms focus more than bedtime scrolling.

---

## 2. Dataset Provenance & Origin

We use the [Brain Rot: Short-Form Video & Attention Span dataset on Kaggle](https://www.kaggle.com/datasets/samartalwar/brain-rot-short-form-video-and-attention-span) (9,000 records, 19 columns). As described by its creator on the dataset page:

> *"Synthesized through non-linear psychophysical differential equations calibrated against published cognitive psychology literature on media multitasking, continuous performance attention tasks (SART), and screen-induced sleep degradation."*

Attention retention (`attention_retention_pct`) is measured relative to Continuous Performance Attention (SART) benchmarks ($90–180\,\text{s}$ baseline focus span corresponding to $60–100\%$ retention). **Explicit Declaration:** Because this dataset is synthetic, our empirical conclusions characterize this calibrated mathematical simulation and **say nothing about real people or clinical human subjects**.

---

## 3. Data Preparation, Feature Selection & Exploration

### 3.1 Hygiene, Feature Selection (`X` vs `Y`) & Good Practices
Starting from the **19 original columns** in `kaggle_data.csv`, we construct **20 numeric input features (`X`)** and separate **2 prediction targets (`Y`)**:
- **Missing & Duplicate Audit:** $0$ missing values and $0$ duplicate participant IDs across $9,000$ records.
- **Columns Excluded from `X`:**
  - `participant_id`: Unique row identifier (`ROT-XXXXX`), non-predictive.
  - `attention_retention_pct` & `cognitive_decay_tier`: Our two prediction targets (`y_reg` and `y_clf`), matching the proposal hypothesis.
  - `sustained_attention_span_sec`: Measures the exact same construct as `attention_retention_pct` in seconds ($r = 0.999999$); excluded from `X` to prevent **target leakage**.
  - `bedtime_scroll_min`: Replaced by `bedtime_scroll_hours` so the same variable is not duplicated in two units.
- **3 Engineered Features Added:** `daily_estimated_swipes = swipes_per_minute * (daily_short_form_hours * 60)`, `bedtime_scroll_hours = bedtime_scroll_min / 60` (consistent with `total_sleep_hours`), and `short_form_ratio = daily_short_form_hours / (total_screen_time_hours + 1e-5)`.
- **One-Hot Encoding (`pd.get_dummies(..., drop_first=True)` → 5 Binary Columns):**
  - `primary_platform` (4 apps) → **3 columns** (`Snapchat Spotlight`, `TikTok`, `YouTube Shorts`; `Instagram Reels` is the reference category when all 3 are `0`).
  - `gender` (3 categories) → **2 columns** (`Male`, `Non-Binary`; `Female` is the reference category when both are `0`).
- **Final Matrix `X` (`20` features) & Conceptual Grouping:** Combines 12 original numeric columns + 3 engineered + 5 One-Hot columns. Conceptually, 16 features reflect upstream usage habits and demographics (what the user does), while 4 indicators (`working_memory_score`, `task_switch_latency_sec`, `brain_fog_score`, `dopamine_burnout_index`) measure downstream neuro-fatigue; keeping both in `X` directly reflects our proposal hypothesis, and Section 5's ablation study isolates the 16 causal habits.
- **Outliers Policy & Metrics:** IQR checks ($k = 1.5$) identify extreme heavy-usage profiles (`swipes_per_minute`: $8.07\%$, `daily_short_form_hours`: $2.71\%$). We **retain these outliers** as valid high-burnout profiles and evaluate regression with **MAE** alongside $R^2$, and imbalanced classification (`Acute Burnout` = $1.2\%$) with **Macro F1** and **Confusion Matrices**.

### 3.2 Exploratory Findings
- **Attention Retention %:** Mean $56.6\%$, median $61.1\%$, range $5.3\%–100.0\%$.
- **Platform Differences & Swipe Pacing:** Daily screen duration is virtually uniform across platforms ($3.15–3.25\text{ h/day}$), yet mean attention retention drops sharply from **YouTube Shorts ($64.2\%$, $4.09\text{ swipes/min}$)** and **Instagram Reels ($59.3\%$, $5.73\text{ swipes/min}$)** down to **TikTok ($52.4\%$, $7.67\text{ swipes/min}$)** and **Snapchat Spotlight ($49.2\%$, $9.16\text{ swipes/min}$)** — confirming that platform-specific swipe velocity drives cognitive decay even at equal watch hours.

---

## 4. Supervised Modeling Results (5 Core Algorithms)

### 4.1 Regression Results (`attention_retention_pct` %)

| Model | Practical | Test $R^2$ | Test MAE (%) | Findings |
|---|---|---|---|---|
| **Dummy Baseline (Mean)** | Good Practices | -0.0000 | 16.81% | Sanity baseline |
| **Linear Regression (OLS)** | P1 / P2 | 0.8857 | 5.52% | Strong linear baseline |
| **Ridge Linear ($\alpha=100$)** | P4 | 0.8856 | 5.51% | L2 weight shrinkage |
| **Polynomial deg 2 (OLS)** | P2 | **0.9294** | **4.48%** | Captures non-linear curvature |
| **Poly deg 2 + Ridge ($\alpha=50$)** | P2 / P4 | **0.9292** | **4.49%** | **Validates Hypothesis 2** |
| **Decision Tree Regressor ($d=7$)** | P9 | 0.9282 | 4.41% | Non-linear tree splits |

### 4.2 Multi-Class Classification Results (`cognitive_decay_tier`)

| Classifier | Practical | Accuracy | Macro F1 | Notes |
|---|---|---|---|---|
| **Dummy Baseline (Most Freq)** | Good Practices | 42.94% | 0.1502 | Sanity baseline |
| **Logistic Regression ($C=10$, L2)** | P3 / P4 | **89.78%** | **0.8854** | **Validates Hypothesis 1** |
| **SVM (Linear, $C=5$)** | P8 | 89.94% | 0.8874 | Linear max-margin hyperplane |
| **SVM (RBF, $C=5$)** | P8 | 90.33% | 0.8442 | Non-linear RBF boundary |
| **Decision Tree (Entropy, $d=7$)** | P9 | 91.94% | 0.9073 | Pruned interpretable rules |
| **Random Forest Classifier (100 trees)** | P10 | **92.39%** | **0.9129** | **Best classifier** (0 healthy misclassified as severe) |

---

## 5. Interpretability & Ablation Studies (P9–P10)

### 5.1 Random Forest Feature Importance (`P10`)
1. `dopamine_burnout_index` ($29.0\%$)
2. `daily_estimated_swipes` ($19.1\%$)
3. `task_switch_latency_sec` ($13.0\%$)
4. `brain_fog_score` ($6.7\%$)
5. `daily_short_form_hours` ($6.6\%$)

### 5.2 Ablation Study (`Poly deg 2 + Ridge` & `Random Forest`)

| Experiment | Regression $R^2$ | Classification Macro F1 |
|---|---|---|
| **Full Model (20 features)** | **0.9292** | **0.9129** |
| **Causal Habits Only (16 features)** | **0.9276** | **0.8110** |
| **Fatigue Metrics Only (4 indicators)** | 0.8534 | 0.8879 |
| **Without Bedtime Scroll** | 0.9292 | 0.9214 |
| **Without Swipe Velocity** | **0.9231** | **0.9027** |

**Key Insight:** Behavioral habits alone (`16` causal features) predict continuous attention retention almost identically to the full model ($R^2 = 0.9276$ vs $0.9292$). However, adding the 4 neuro-fatigue indicators boosts tier classification Macro F1 from $0.8110$ to $0.9129$, confirming why our hypothesis combines both. Moreover, removing swipe velocity degrades both tasks more than removing bedtime scrolling.

---

## 6. Conclusions
With only 5 well-understood algorithms from Practicals `P1`–`P10` (`Regularized Linear & Poly Regression`, `Logistic Regression`, `SVC`, `Decision Tree`, and `Random Forest`), we validated both official hypotheses cleanly and confirmed that swiping velocity is a stronger behavioral driver of attention loss than late-night scrolling within this synthetic simulation.
