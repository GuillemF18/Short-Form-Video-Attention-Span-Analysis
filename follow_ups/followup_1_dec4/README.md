# Follow-Up #1: Obtain, Scrub & Explore (Dec 4)

**Course:** Fundamentals of Machine Learning (UAB)  
**Authors:** Abril Parages Ripodas *(NIU: 1789076)*, Guillem Fernández Romans *(NIU: 1794663)*  
**Date:** December 4, 2026  
**Milestone Scope:** OSEMN Framework — Phases 1, 2, and 3 (+ *Good Practices for Projects*)  

---

## 1. Project Goal & Official Hypothesis

We formulate our investigation around the core hypothesis presented to the course professors:
> *"The aim would be to investigate the relationship between daily short-form media habits (such as screen time, swipe frequency, and bedtime scrolling) and human cognitive performance.*  
> *We hypothesize that usage patterns, combined with neuro-fatigue indicators, can accurately classify an individual’s cognitive decay severity tier using supervised learning models such as Logistic Regression. Furthermore, we will evaluate whether continuous attention retention percentage can be reliably predicted via regularized linear and polynomial regression."*

---

## 2. Compliance with Teacher Follow-Up #1 & Good Practices Specifications

This milestone strictly addresses the four Follow-Up #1 requirements and applies the checklist from *Good Practices for Projects.pdf* (Oguz Mulayim):

### Point 1: Team Organization & Collaborative Agreement
* **Team Members:** Abril Parages Ripodas *(NIU: 1789076)* and Guillem Fernández Romans *(NIU: 1794663)*.
* **Coordination Cadence:** Weekly synchronization meetings on Wednesdays after practical laboratory sessions, complemented by an asynchronous Discord workspace.
* **Role & Task Division:**
  * **Abril:** Lead for **Exploratory Data Analysis (Phase 3: Explore)** — statistical summaries, cross-platform comparisons (TikTok vs Reels vs Shorts vs Spotlight), univariate distribution plots of `attention_retention_pct` and `cognitive_decay_tier`, and Pearson correlation heatmaps.
  * **Guillem Fernández Romans:** Lead for **Data Hygiene & Experimental Protocol (Phases 1 & 2: Obtain & Scrub)** — auditing raw data integrity, verifying provenance from `kaggle_metadata.json`, outlier policy, feature engineering, early stratified Train/Test split (`RANDOM_SEED = 42`), and mapping candidate algorithms strictly from Practicals P1–P11.

### Point 2: Data Ingestion & Initial Exploration
* **Data Source:** [Brain Rot: Short-Form Video & Attention Span dataset on Kaggle](https://www.kaggle.com/datasets/samartalwar/brain-rot-short-form-video-and-attention-span) (`data/kaggle_data.csv`, 9,000 participant rows × 19 features).
* **Data Origin:** As described by its creator on Kaggle (*"Synthesized through non-linear psychophysical differential equations..."*), the dataset is synthetic; all findings describe this mathematical simulation rather than real clinical patients.
* **Initial Exploration Findings:**
  * **Continuous Target (`attention_retention_pct`):** Mean attention retention is $56.6\%$ (median: $61.1\%$, range: $5.3\%$ to $100\%$).
  * **Imbalanced Classification Target (`cognitive_decay_tier`):** Normal Focus ($42.9\%$), Mild Strain ($40.9\%$), Severe Fragmentation ($15.1\%$), Acute Burnout ($1.2\%$).
  * **Platform Invariance:** Cross-platform averages are virtually identical across TikTok ($52.1\%$), IG Reels ($52.4\%$), YT Shorts ($52.7\%$), and Snapchat Spotlight ($52.0\%$). The habit and swipe pacing drive decay, not the specific app brand.
  * **Correlation Drivers (Causal Habits vs. Fatigue Metrics):** Among causal habits, strongest correlations with attention retention are `daily_short_form_hours` ($r = -0.762$), `bedtime_scroll_min` ($r = -0.724$), and `total_screen_time_hours` ($r = -0.715$). Among downstream neuro-fatigue metrics, strongest correlations are `task_switch_latency_sec` ($r = -0.889$), `dopamine_burnout_index` ($r = -0.870$), and `working_memory_score` ($r = +0.790$).

### Point 3: Data Cleaning, Outlier Policy & Preparation (*Good Practices*)
* **Missing Values & Leakage Audit:** Audited all 9,000 records; confirmed 0 missing values and 0 duplicated IDs. Explicitly excluded `sustained_attention_span_sec` from model inputs ($r = 0.999999$ with `attention_retention_pct`) to prevent target leakage.
* **Outlier Audit & Metric Choice (*Good Practices PDF*):** IQR inspection detects extreme heavy-usage profiles (`daily_short_form_hours`, `swipes_per_minute`, `bedtime_scroll_min`). Following *Good Practices*, we **keep these outliers intentionally** because they represent high-risk burnout users, and therefore select **MAE** (Mean Absolute Error) alongside $R^2$ for regression, and **Macro F1-Score** + **Confusion Matrix** (Lecture 3) for the imbalanced 4-class target.
* **Feature Engineering:** Created intuitive behavioral ratios:
  * `daily_estimated_swipes = swipes_per_minute * (daily_short_form_hours * 60)`
  * `bedtime_scroll_hours = bedtime_scroll_min / 60` (replacing `bedtime_scroll_min` in `X` to avoid linear collinearity)
  * `short_form_ratio = daily_short_form_hours / (total_screen_time_hours + 1e-5)`
* **Variable Grouping (Causal Habits vs. Cognitive Metrics):** In `followup_1_obtain_scrub_explore.ipynb`, we conceptually group variables into two named lists — **Causal / Behavioral Habit Variables** (`causal_habit_cols`: usage hours, swipe speed, bedtime scrolling, sleep, demographics) and **Cognitive & Neuro-Fatigue Metrics** (`cognitive_metric_cols`: working memory, task-switch latency, brain fog, dopamine burnout, and target outcomes) — for clarity in future modeling and ablation, while working with the full unified dataset together (`X`).
* **Early Stratified Split & Scaler Discipline (*Good Practices PDF*):** Performed an 80/20 stratified split (`RANDOM_SEED = 42`, stratified on `cognitive_decay_tier`) immediately after preprocessing so the 1,800-row Test set stays untouched until final evaluation. `StandardScaler` (P2) is fitted on the **Train set only** and then applied to Test.
* Clean data is stored in `data/cleaned_engineered_data.csv`.

### Point 4: Candidate Models Strictly from Course Practicals (P1–P11 + *Good Practices*)
Every algorithm planned for Follow-Up #2 is taken strictly from the laboratory notebooks (`P1` through `P11`) and course lectures:
* **Sanity Baselines (*Good Practices PDF*):**
  * `DummyRegressor(strategy='mean')` and `DummyClassifier(strategy='most_frequent')`.
* **For Continuous Attention Retention (%) Prediction (Regression):**
  1. `LinearRegression` (Multiple Linear Regression, P1 & P2).
  2. `PolynomialFeatures(degree=2)` (Polynomial Regression, P2 & P4).
  3. `Ridge` ($L_2$) and `Lasso` ($L_1$) Regularization tuned via 5-fold `GridSearchCV` on Train only (P4 & Lecture 4).
  4. `DecisionTreeRegressor` (P9–P10), `AdaBoostRegressor` (P10), and `GradientBoostingRegressor` (P10).
* **For Multi-class Cognitive Decay Severity (Classification):**
  1. `LogisticRegression(penalty='l2')` tuned via 5-fold CV (P3 & P4) — primary hypothesis classifier.
  2. `GaussianNB` evaluated with `ShuffleSplit` cross-validation (P5).
  3. `KNeighborsClassifier` and `SVC` (Linear & RBF kernels) tuned via `GridSearchCV` (P8).
  4. `DecisionTreeClassifier(criterion='entropy')` tuned with `GridSearchCV`, `VotingClassifier` (soft ensemble of LogReg + GNB + Tree), `BaggingClassifier`, and `RandomForestClassifier` (P9–P10).
  5. `GaussianMixture` (EM generative density classifier per class, P11).

---

## 3. Standalone Deliverables in this Folder

This folder is **100% self-contained** and can be opened or submitted independently in VS Code / Jupyter:

* `followup_1_obtain_scrub_explore.ipynb`: Reproducible Jupyter notebook executing Obtain, Scrub, Outlier Audit, Early Stratified Split, and Explore using local `data/kaggle_data.csv`.
* `data/`:
  * `kaggle_data.csv`: Raw Kaggle dataset (9,000 rows × 19 columns).
  * `kaggle_metadata.json`: Official Kaggle provenance metadata.
  * `cleaned_engineered_data.csv`: Scrubbed and engineered dataset.
* `figures/`: High-resolution exploratory figures (`fig1_distributions.png` through `fig5_attention_decay_curve.png`).
* `requirements.txt`: Python package dependencies for standalone execution.
