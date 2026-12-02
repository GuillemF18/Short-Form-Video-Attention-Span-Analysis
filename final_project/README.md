# Final Project Deliverables: Short-Form Media & Cognitive Performance

**Course:** Fundamentals of Machine Learning (UAB)  
**Authors:** Abril Parages Ripodas *(NIU: 1789076)*, Guillem Fernández Romans *(NIU: 1794663)*  
**Academic Year:** 2026/2026  

---

## Deliverables Directory Structure

```
final_project/
├── data/cleaned_engineered_data.csv       # Preprocessed 9,000-row cohort
├── figures/                               # Clean figures (Fig 1 – Fig 9)
├── models/                                # Saved .joblib models & pipeline_metrics.json
├── notebooks/end_to_end_pipeline.ipynb    # Master Jupyter Notebook (P1–P11 + Good Practices)
├── presentation/                          # Interactive Web Presentation & Simulator
└── report/REPORT.md                       # Formal 5-page academic report
```

---

## Course Practicals Applied (Strictly P1–P11 + *Good Practices*)
- **Good Practices:** Fixed `RANDOM_SEED=42`, stratified Train/Test split before modeling, `StandardScaler` fit on Train only, `DummyRegressor` / `DummyClassifier` baselines, 5-fold CV tuning on Train only, and `MAE` metric justification for retained outliers.
- **P1 & P2:** `LinearRegression`, `StandardScaler`, `PolynomialFeatures(degree=2)`.
- **P3 & P4:** `LogisticRegression(penalty='l2')`, `Ridge`, `Lasso`, 5-fold CV tuning.
- **P5:** `GaussianNB` with `ShuffleSplit` cross-validation.
- **P8:** `KNeighborsClassifier` and `SVC` (Linear/RBF) via `GridSearchCV`.
- **P9–P10:** `DecisionTreeClassifier` / `Regressor`, `VotingClassifier`, `BaggingClassifier`, `RandomForestClassifier`, `AdaBoostRegressor`, `GradientBoostingRegressor`.
- **P11:** `GaussianMixture` (EM generative density classifier per class).

---

## Key Verified Results
1. **Regression (`attention_retention_pct` %):** Dummy ($R^2 = 0.00$, MAE = 16.81%), Ridge/Lasso ($R^2 = 0.8858$, MAE = 5.52%), **Poly deg 2 + Ridge** ($R^2 = 0.9292$, MAE = 4.49%), **Gradient Boosting** ($R^2 = 0.9324$, MAE = 4.31%).
2. **Classification (`cognitive_decay_tier`):** Dummy (42.94%), **Logistic Regression [P3/P4]** (89.78%, Macro F1 = 0.8854), **Bagging Classifier [P10]** (92.50%, Macro F1 = 0.9275), **Random Forest [P10]** (92.39%, 100% precision on Acute Burnout).
3. **Ablation:** Removing swipe velocity drops $R^2$ from 0.9326 to 0.9199, whereas removing bedtime scrolling leaves $R^2$ at 0.9332.
