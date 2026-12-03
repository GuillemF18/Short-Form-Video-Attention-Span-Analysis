# Fundamentals of Machine Learning — Final Project

## Short-Form Media Habits & Cognitive Performance Decay
**Institution:** Autonomous University of Barcelona (UAB) & IIIA-CSIC  
**Course:** Fundamentals of Machine Learning (2026/2026)  
**Authors:** Abril Parages Ripodas *(NIU: 1789076)*, Guillem Fernández Romans *(NIU: 1794663)*  
**Methodological Framework:** OSEMN (*Obtain, Scrub, Explore, Model, iNterpret*) & *Good Practices for Projects*  

---

## 📌 Official Project Hypothesis

> *"The aim would be to investigate the relationship between daily short-form media habits (such as screen time, swipe frequency, and bedtime scrolling) and human cognitive performance. We hypothesize that usage patterns, combined with neuro-fatigue indicators, can accurately classify an individual’s cognitive decay severity tier using supervised learning models such as Logistic Regression. Furthermore, we will evaluate whether continuous attention retention percentage can be reliably predicted via regularized linear and polynomial regression."*

### 🔍 Selected Course Algorithms (5 Core Models from P1–P10 + *Good Practices*)
* **Good Practices:** Fixed `RANDOM_SEED = 42`, early 80/20 stratified split, `StandardScaler` fit on Train only, `DummyRegressor` / `DummyClassifier` baselines, 5-fold `GridSearchCV` tuning on Train only, and `MAE` metric for kept outliers.
1. **Regularized Linear & Polynomial Regression (`P1`, `P2`, `P4`):** `LinearRegression`, `PolynomialFeatures(degree=2)`, and `Ridge` ($L_2$).
2. **Logistic Regression (`P3`, `P4`):** L2-regularized multi-class classifier.
3. **Support Vector Machine (`P8`):** `SVC` (`linear` and `rbf` kernels).
4. **Decision Tree (`P9`):** `DecisionTreeClassifier(criterion='entropy')` & `DecisionTreeRegressor` with depth pruning (`max_depth = 7`).
5. **Random Forest (`P10`):** `RandomForestClassifier` (100 trees) + feature importances & ablation study.

### 🛡️ Data Provenance & Feature Organization (`19` Raw → `20` `X` + `2` `Y`)
* **Dataset:** [Kaggle - Brain Rot: Short-Form Video & Attention Span](https://www.kaggle.com/datasets/samartalwar/brain-rot-short-form-video-and-attention-span) (9,000 records, `data/kaggle_data.csv` & `data/kaggle_metadata.json`).
* **Origin:** Per the Kaggle description (*"Synthesized through non-linear psychophysical differential equations calibrated against published cognitive psychology literature on media multitasking, continuous performance attention tasks (SART), and screen-induced sleep degradation"*), the dataset is synthetic and conclusions describe this mathematical simulation rather than real clinical patients.
* **Excluded from `X`:** `participant_id` (ID), `attention_retention_pct` & `cognitive_decay_tier` (our `Y` targets), `sustained_attention_span_sec` ($r = 0.999999$ target leakage), and `bedtime_scroll_min` (replaced by `bedtime_scroll_hours`).
* **Engineered & One-Hot (`X` = 20 features):** 12 original numeric + 3 engineered (`daily_estimated_swipes`, `bedtime_scroll_hours`, `short_form_ratio`) + 5 One-Hot binary columns (`drop_first=True`: 3 platforms vs. `Instagram Reels`, and 2 genders vs. `Female`), combining 16 behavioral/demographic features with 4 neuro-fatigue metrics (`working_memory_score`, `task_switch_latency_sec`, `brain_fog_score`, `dopamine_burnout_index`).

---

## 🗂️ Repository Structure

```
ML_PROJECT/
├── data/                                 # Raw Kaggle dataset & metadata
├── follow_ups/                           # Standalone follow-up deliverables
│   ├── followup_1_dec4/                  # Entrega 1 (Obtain, Scrub, Explore + standalone data)
│   └── followup_2_dec11/                 # Entrega 2 (Model & iNterpret + standalone data)
├── final_project/                        # Master deliverables
│   ├── data/                             # Raw + cleaned dataset
│   ├── figures/                          # Fig 1 – Fig 10
│   ├── models/                           # Saved .joblib models & pipeline_metrics.json
│   ├── notebooks/end_to_end_pipeline.ipynb
│   ├── presentation/index.html           # Interactive Presentation & Live Simulator
│   └── report/REPORT.md                  # 5-Page Academic Report
├── Project development instructions.md
├── Project Instructions (teacher).pdf
├── requirements.txt
└── run_experiments.py
```

---

## 🏆 Key Verified Findings (20 Clean Input Features)

### 1. Continuous Regression (`attention_retention_pct` %)
* **Dummy Baseline (Mean):** $R^2 = -0.0000$, $\text{MAE} = 16.81\%$
* **Linear OLS (`P1`/`P2`) & Ridge ($\alpha=100$, `P4`):** $R^2 = 0.8857 / 0.8856$, $\text{MAE} = 5.52\% / 5.51\%$
* **Polynomial deg 2 (`P2`) & Poly deg 2 + Ridge ($\alpha=50$, `P2`/`P4`):** $\mathbf{R^2 = 0.9294 / 0.9292}$, $\mathbf{\text{MAE} = 4.48\% / 4.49\%}$
* **Decision Tree Reg (`depth=7`, `P9`):** $R^2 = 0.9282$, $\text{MAE} = 4.41\%$

### 2. Multi-Class Classification (`cognitive_decay_tier`)
* **Dummy Baseline (Most Freq):** Acc = 42.94%, Macro F1 = 0.1502
* **Logistic Regression (`C=10`, `P3`/`P4`):** **Acc = 89.78%, Macro F1 = 0.8854** *(Hypothesis 1 Confirmed)*
* **SVM Linear (`C=5`, `P8`) / RBF (`C=5`, `P8`):** Acc = 89.94% / 90.33%, Macro F1 = 0.8874 / 0.8442
* **Decision Tree (`depth=7`, `P9`):** Acc = 91.94%, Macro F1 = 0.9073
* **Random Forest Classifier (`P10`):** **Acc = 92.39%, Macro F1 = 0.9129**

### 3. Quick-Start Reproduction
```bash
pip install -r requirements.txt
python run_experiments.py
```
