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

### Point 1: Team Organization & Collaborative Agreement
* **Team Members:** Abril Parages Ripodas *(NIU: 1789076)* and Guillem Fernández Romans *(NIU: 1794663)*.
* **Coordination Cadence:** Weekly synchronization meetings on Wednesdays after practical laboratory sessions, complemented by an asynchronous Discord workspace.
* **Role & Task Division:**
  * **Abril Parages Ripodas:** Lead for **Exploratory Data Analysis (Phase 3: Explore)** — statistical summaries, cross-platform comparisons, univariate distribution plots of `attention_retention_pct` and `cognitive_decay_tier`, and correlation heatmaps.
  * **Guillem Fernández Romans:** Lead for **Data Hygiene & Experimental Protocol (Phases 1 & 2: Obtain & Scrub)** — dataset provenance verification, IQR outlier policy, feature engineering, early stratified Train/Test split (`RANDOM_SEED = 42`), and candidate model planning.

### Point 2: Data Ingestion & Initial Exploration
* **Data Source:** [Brain Rot: Short-Form Video & Attention Span dataset on Kaggle](https://www.kaggle.com/datasets/samartalwar/brain-rot-short-form-video-and-attention-span) (`data/kaggle_data.csv`, 9,000 participant rows × 19 features).
* **Data Origin:** As described on Kaggle (*"Synthesized through non-linear psychophysical differential equations calibrated against published cognitive psychology literature on media multitasking, continuous performance attention tasks (SART), and screen-induced sleep degradation"*), the dataset is synthetic; all findings describe this mathematical simulation rather than real clinical patients.
* **Initial Exploration Findings:**
  * **Continuous Target (`attention_retention_pct`):** Mean attention retention is $56.6\%$ (median: $61.1\%$, range: $5.3\%$ to $100\%$).
  * **Imbalanced Classification Target (`cognitive_decay_tier`):** Normal Focus ($42.9\%$), Mild Strain ($40.9\%$), Severe Fragmentation ($15.1\%$), Acute Burnout ($1.2\%$).
  * **Platform Differences & Swipe Velocity:** Daily hours are practically identical across apps ($3.15–3.25\text{ h/day}$), yet average attention retention drops markedly from **YouTube Shorts ($64.2\%$)** and **Instagram Reels ($59.3\%$)** to **TikTok ($52.4\%$)** and **Snapchat Spotlight ($49.2\%$)** — driven by higher swiping speed ($4.09 \to 5.73 \to 7.67 \to 9.16\text{ swipes/min}$).

### Point 3: Data Cleaning, Input/Target Organization (`X` vs `Y`) & Split (*Good Practices*)
Starting from the **19 original columns** in `kaggle_data.csv`, we build **20 numeric input features (`X`)** and separate our **2 prediction targets (`Y`)**:
* **Missing Values & Outlier Policy (`k = 1.5 * IQR`):** Verified 0 missing values and 0 duplicated IDs. Kept extreme-usage outliers intentionally as genuine acute-burnout profiles, motivating **MAE** alongside $R^2$ for regression and **Macro F1** for imbalanced classification.
* **Columns Excluded from `X`:** `participant_id` (unique ID), `attention_retention_pct` & `cognitive_decay_tier` (our `Y` targets `y_reg` and `y_clf`), `sustained_attention_span_sec` ($r = 0.999999$ with `attention_retention_pct`, excluded to prevent **target leakage**), and `bedtime_scroll_min` (replaced by `bedtime_scroll_hours` so the same variable is not duplicated in two units).
* **3 Engineered Features Added:** `daily_estimated_swipes` (`swipes_per_minute * daily_short_form_hours * 60`), `bedtime_scroll_hours` (`bedtime_scroll_min / 60`), and `short_form_ratio` (`daily_short_form_hours / (total_screen_time_hours + 1e-5)`).
* **One-Hot Encoding (`pd.get_dummies(..., drop_first=True)` → 5 Binary Columns):**
  * `primary_platform` (4 apps) → **3 columns** (`Snapchat Spotlight`, `TikTok`, `YouTube Shorts`; `Instagram Reels` is the reference category when all 3 are `0`).
  * `gender` (3 categories) → **2 columns** (`Male`, `Non-Binary`; `Female` is the reference category when both are `0`).
* **Final Input Matrix `X` (`20` features) & Early Split:** Combines 12 original numeric features (usage habits, sleep/demographics, and 4 neuro-fatigue indicators: `working_memory_score`, `task_switch_latency_sec`, `brain_fog_score`, `dopamine_burnout_index`) + 3 engineered + 5 One-Hot columns. Split 80/20 stratified (`RANDOM_SEED = 42`), fitting `StandardScaler` on **Train only**.

### Point 4: Candidate Models Planned (5 Core Algorithms from P1–P10 + Dummy Baselines)
* **Sanity Baselines (*Good Practices*):** `DummyRegressor` & `DummyClassifier`.
* **1. Regularized Linear & Polynomial Regression (`P1`, `P2`, `P4`):** `LinearRegression`, `PolynomialFeatures(degree=2)`, and `Ridge` ($L_2$) for predicting `attention_retention_pct`.
* **2. Logistic Regression (`P3`, `P4`):** L2-regularized multi-class classifier for `cognitive_decay_tier`.
* **3. Support Vector Machine (`P8`):** `SVC` with `linear` and `rbf` kernels.
* **4. Decision Tree (`P9`):** `DecisionTreeClassifier(criterion='entropy')` and `DecisionTreeRegressor` with depth pruning.
* **5. Random Forest (`P10`):** `RandomForestClassifier` (100 trees) + feature importances & ablation study.

---

## 3. Standalone Deliverables in this Folder

* `followup_1_obtain_scrub_explore.ipynb`: Executed Jupyter notebook covering Obtain, Scrub, Outlier Audit, Early Stratified Split, and Explore.
* `data/`: `kaggle_data.csv`, `kaggle_metadata.json`, and `cleaned_engineered_data.csv`.
* `figures/`: Exploratory figures (`fig1_distributions.png` through `fig5_attention_decay_curve.png`).
* `requirements.txt`: Python dependencies for standalone execution.
