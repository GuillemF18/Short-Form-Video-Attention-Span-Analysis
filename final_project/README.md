# Final Project Deliverables: Short-Form Media & Cognitive Performance

**Course:** Fundamentals of Machine Learning (UAB)  
**Authors:** Abril Parages Ripodas *(NIU: 1789076)*, Guillem Fernández Romans *(NIU: 1794663)*  
**Academic Year:** 2026/2026  

---

## Deliverables Directory Structure

```
final_project/
├── data/                                  # kaggle_data.csv, kaggle_metadata.json & cleaned_engineered_data.csv
├── figures/                               # Clean figures (Fig 1 – Fig 10)
├── models/                                # Saved .joblib models & pipeline_metrics.json
├── notebooks/end_to_end_pipeline.ipynb    # Master Jupyter Notebook (5 Core Algorithms + Good Practices)
├── presentation/                          # Interactive Web Presentation & Simulator
└── report/REPORT.md                       # Formal 5-page academic report
```

---

## Feature Organization (`19` Raw Columns → `20` Inputs `X` + `2` Targets `Y`)
* **Excluded from `X`:** `participant_id` (unique ID), `attention_retention_pct` & `cognitive_decay_tier` (`Y` targets), `sustained_attention_span_sec` ($r = 0.999999$ leakage prevention), and `bedtime_scroll_min` (replaced by `bedtime_scroll_hours`).
* **Final Matrix `X` (`20` features):** 12 original numeric columns + **3 engineered** (`daily_estimated_swipes`, `bedtime_scroll_hours`, `short_form_ratio`) + **5 One-Hot** (`drop_first=True`: `Snapchat Spotlight`, `TikTok`, `YouTube Shorts` with `Instagram Reels` as reference; `Male`, `Non-Binary` with `Female` as reference).

---

## 5 Core Algorithms Applied (P1–P10 + *Good Practices*)
- **Good Practices:** Fixed `RANDOM_SEED=42`, early 80/20 stratified split, `StandardScaler` fit on Train only, `DummyRegressor` / `DummyClassifier` baselines, 5-fold `GridSearchCV` tuning on Train only, and `MAE` metric justification for retained outliers.
1. **Regularized Linear & Polynomial Regression (`P1`, `P2`, `P4`):** `LinearRegression`, `PolynomialFeatures(degree=2)`, and `Ridge` ($L_2$).
2. **Logistic Regression (`P3`, `P4`):** L2-regularized multi-class classifier.
3. **Support Vector Machine (`P8`):** `SVC` (`linear` and `rbf` kernels).
4. **Decision Tree (`P9`):** `DecisionTreeClassifier(criterion='entropy')` & `DecisionTreeRegressor` with depth pruning (`max_depth=7`).
5. **Random Forest (`P10`):** `RandomForestClassifier` (100 trees) + feature importances & ablation analysis.

---

## Key Verified Results
1. **Regression (`attention_retention_pct` %):** Dummy ($R^2 = -0.00$, MAE = 16.81%), Ridge Linear ($R^2 = 0.8856$, MAE = 5.51%), **Poly deg 2 + Ridge** ($R^2 = 0.9292$, MAE = 4.49%), **Decision Tree Reg** ($R^2 = 0.9282$, MAE = 4.41%).
2. **Classification (`cognitive_decay_tier`):** Dummy (42.94%), **Logistic Regression [P3/P4]** (89.78%, Macro F1 = 0.8854), **SVM Linear / RBF [P8]** (89.94% / 90.33%), **Decision Tree [P9]** (91.94%), **Random Forest [P10]** (92.39%, Macro F1 = 0.9129).
3. **Ablation:** **Causal Habits Only (16 features)** maintains $R^2 = 0.9276$ in continuous regression, while adding the 4 neuro-fatigue metrics raises classification Macro F1 from $0.8110$ to $0.9129$.
