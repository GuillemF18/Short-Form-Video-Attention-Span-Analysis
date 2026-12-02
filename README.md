# Fundamentals of Machine Learning — Final Project

## Short-Form Media Habits & Cognitive Performance Decay
**Institution:** Autonomous University of Barcelona (UAB) & IIIA-CSIC  
**Course:** Fundamentals of Machine Learning (2026/2026)  
**Authors:** Abril Parages Ripodas *(NIU: 1789076)*, Guillem Fernández Romans *(NIU: 1794663)*  
**Methodological Framework:** OSEMN (*Obtain, Scrub, Explore, Model, iNterpret*) & *Good Practices for Projects*  

---

## 📌 Official Project Hypothesis

> *"The aim would be to investigate the relationship between daily short-form media habits (such as screen time, swipe frequency, and bedtime scrolling) and human cognitive performance. We hypothesize that usage patterns, combined with neuro-fatigue indicators, can accurately classify an individual’s cognitive decay severity tier using supervised learning models such as Logistic Regression. Furthermore, we will evaluate whether continuous attention retention percentage can be reliably predicted via regularized linear and polynomial regression."*

### 🔍 Course Scope: Strictly Practicals P1–P11 & *Good Practices*
All code, models, and evaluation protocols follow strictly what was taught in the laboratory notebooks (`P1` to `P11`) and `Good Practices for Projects.pdf`:
* **Good Practices:** Fixed `RANDOM_SEED = 42`, stratified 80/20 Train/Test split before modeling, `StandardScaler` fit on Train only, `DummyRegressor` / `DummyClassifier` sanity baselines, 5-fold `GridSearchCV` / `ShuffleSplit` tuning on Train only, and `MAE` metric justification for kept outliers.
* **P1 & P2:** `LinearRegression` (OLS), `StandardScaler`, `PolynomialFeatures(degree=2)`.
* **P3 & P4:** `LogisticRegression(penalty='l2')`, `Ridge` ($L_2$), `Lasso` ($L_1$), 5-fold Cross-Validation.
* **P5:** `GaussianNB` with `ShuffleSplit` CV.
* **P8:** `KNeighborsClassifier` (k-NN) & `SVC` (Linear / RBF kernels) via `GridSearchCV`.
* **P9–P10:** `DecisionTreeClassifier(criterion='entropy')`, `VotingClassifier`, `BaggingClassifier`, `RandomForestClassifier`, `DecisionTreeRegressor`, `AdaBoostRegressor`, `GradientBoostingRegressor`.
* **P11:** Density estimation / EM via generative `GaussianMixture` per class.

### 🛡️ Teacher Feedback Compliance (Data Provenance)
* **Dataset:** [Kaggle - Brain Rot: Short-Form Video & Attention Span](https://www.kaggle.com/datasets/samartalwar/brain-rot-short-form-video-and-attention-span) (9,000 records, `data/kaggle_data.csv` & `data/kaggle_metadata.json`).
* **Provenance Declaration:** Per `kaggle_metadata.json`, records were **synthesized using non-linear differential equations** calibrated on SART attention benchmarks. Consequently, all models and conclusions describe this mathematical simulation and **say nothing about real clinical people**.

---

## 🗂️ Repository Structure

```
ML_PROJECT/
├── data/                                 # Raw Kaggle dataset & metadata
│   ├── kaggle_data.csv                   # 9,000 participant records × 19 features
│   └── kaggle_metadata.json              # Official Kaggle JSON schema & provenance
│
├── follow_ups/                           # Grouped milestone deliverables
│   ├── followup_1_dec4/                  # Entrega 1: Obtain, Scrub, Explore + Good Practices
│   │   ├── data/cleaned_engineered_data.csv
│   │   ├── figures/                      # Fig 1 – Fig 5 (Exploration only)
│   │   ├── followup_1_obtain_scrub_explore.ipynb
│   │   └── README.md
│   │
│   └── followup_2_dec11/                 # Entrega 2: Model & iNterpret
│       ├── figures/                      # Fig 6 – Fig 9 (Benchmarks, Confusion, Ablation)
│       ├── followup_2_modeling_and_interpretation.ipynb
│       ├── pipeline_metrics.json
│       └── README.md
│
├── final_project/                        # Master Final Deliverables
│   ├── data/cleaned_engineered_data.csv
│   ├── figures/                          # Full suite Fig 1 – Fig 9
│   ├── models/                           # Saved .joblib models & pipeline_metrics.json
│   ├── notebooks/end_to_end_pipeline.ipynb
│   ├── presentation/index.html           # Interactive Presentation & Live Simulator
│   ├── report/REPORT.md                  # 5-Page Academic Report
│   └── README.md
│
├── Project development instructions.md
├── Project Instructions (teacher).pdf
├── requirements.txt
└── run_experiments.py
```

---

## 🏆 Key Verified Findings

### 1. Continuous Regression (`attention_retention_pct` %)
* **Dummy Baseline (Mean):** $R^2 = -0.0000$, $\text{MAE} = 16.81\%$
* **Linear OLS [P1/P2]:** $R^2 = 0.8857$, $\text{MAE} = 5.52\%$
* **Ridge ($L_2$, $\alpha=100$) / Lasso ($L_1$, $\alpha=0.05$) [P4]:** $R^2 = 0.8856 / 0.8858$, $\text{MAE} = 5.51\% / 5.52\%$
* **Polynomial deg 2 + Ridge ($\alpha=50$) [P2/P4]:** $\mathbf{R^2 = 0.9292}$, $\mathbf{\text{MAE} = 4.49\%}$
* **Decision Tree Reg ($d=7$) [P9]:** $R^2 = 0.9282$, $\text{MAE} = 4.41\%$
* **AdaBoost Regressor [P10]:** $R^2 = 0.9303$, $\text{MAE} = 4.39\%$
* **Gradient Boosting Regressor [P10]:** $\mathbf{R^2 = 0.9324}$, $\mathbf{\text{MAE} = 4.32\%}$

### 2. Multi-Class Classification (`cognitive_decay_tier`)
* **Dummy Baseline (Most Freq):** Acc = 42.94%, Macro F1 = 0.1502
* **Gaussian Naïve Bayes [P5]:** Acc = 85.72%, Macro F1 = 0.8176
* **GMM (EM Generative) [P11]:** Acc = 87.11%, Macro F1 = 0.8495
* **k-NN ($k=15$) [P8]:** Acc = 87.17%, Macro F1 = 0.8148
* **SVM RBF / Linear [P8]:** Acc = 90.33% / 89.94%, Macro F1 = 0.8442 / 0.8874
* **Logistic Regression ($C=10$, L2) [P3/P4]:** **Acc = 89.78%, Macro F1 = 0.8854** *(Hypothesis 1 Confirmed)*
* **Voting Classifier (Soft) [P10]:** Acc = 90.00%, Macro F1 = 0.8894
* **Decision Tree ($d=7$) [P9]:** Acc = 91.94%, Macro F1 = 0.9073
* **Random Forest Classifier [P10]:** Acc = 92.39%, Macro F1 = 0.9129
* **Bagging Classifier [P10]:** **Acc = 92.50%, Macro F1 = 0.9275** *(Best classifier)*

### 3. Quick-Start Reproduction
```bash
pip install -r requirements.txt
python run_experiments.py
```
