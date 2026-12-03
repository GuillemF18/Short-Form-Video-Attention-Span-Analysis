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
  * **Platform Invariance:** Cross-platform averages are virtually identical across TikTok ($52.1\%$), IG Reels ($52.4\%$), YT Shorts ($52.7\%$), and Snapchat Spotlight ($52.0\%$).

### Point 3: Data Cleaning, Outlier Policy & Preparation (*Good Practices*)
* **Missing Values & Leakage Prevention:** Verified 0 missing values and 0 duplicated IDs. Excluded `participant_id` and `sustained_attention_span_sec` ($r = 0.999999$ with `attention_retention_pct`) from inputs `X`.
* **Outlier Policy (`k = 1.5 * IQR`):** Detected heavy-usage outliers and decided to **keep them intentionally** as genuine extreme-fatigue behaviors, motivating **MAE** alongside $R^2$ for regression and **Macro F1** for imbalanced classification.
* **Feature Engineering & Encoding:** Created `daily_estimated_swipes`, `bedtime_scroll_hours` (replacing `bedtime_scroll_min` in `X` to avoid collinearity), and `short_form_ratio`, plus 5 binary One-Hot columns (`drop_first=True` on `primary_platform` and `gender`), producing **20 clean input features in `X`**.
* **Early Stratified Split:** 80/20 stratified split (`RANDOM_SEED = 42`, `stratify=y_clf`), fitting `StandardScaler` on **Train only**.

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
