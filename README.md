# Fundamentals of Machine Learning — Final Project

## Short-Form Media Habits & Cognitive Performance Decay
**Institution:** Autonomous University of Barcelona (UAB) & IIIA-CSIC  
**Course:** Fundamentals of Machine Learning (2026/2026)  
**Authors:** Abril Parages Ripodas *(NIU: 1789076)*, Guillem Fernández Romans *(NIU: 1794663)*  
**Methodological Framework:** OSEMN (*Obtain, Scrub, Explore, Model, iNterpret*) & *Good Practices for Projects*

---

## 📌 Official Hypothesis & Classification Scope

> *"The aim would be to investigate the relationship between daily short-form media habits (such as screen time, swipe frequency, and bedtime scrolling) and human cognitive performance. We hypothesize that usage patterns, combined with neuro-fatigue indicators, can accurately classify an individual’s cognitive decay severity tier using supervised learning models such as Logistic Regression."*

* **Target Evaluated (`cognitive_decay_tier`, 4 ordinal tiers):** `Normal / Intact Focus` (`42.9%`), `Mild Attentional Strain` (`40.9%`), `Severe Focus Fragmentation` (`15.1%`), and `Acute Brain Rot / Executive Burnout` (`1.2%`).
* **Selected Classifiers:** `DummyClassifier` *(sanity floor)*, **`LogisticRegression` (`L2`)**, **`SVC` (`RBF` kernel)**, **`RandomForestClassifier`**, and **`VotingClassifier` (`Hard` vs `Soft` Voting)** + Systematic Ablation Studies.

### 🛡️ Data Provenance & Feature Organization (`19` Raw → `20` `X` + `2` `Y`)
* **Dataset:** [Kaggle - Brain Rot: Short-Form Video & Attention Span](https://www.kaggle.com/datasets/samartalwar/brain-rot-short-form-video-and-attention-span) (`9,000` records, `data/kaggle_data.csv` & `data/kaggle_metadata.json`).
* **Origin:** Per the Kaggle description (*"Synthesized through non-linear psychophysical differential equations calibrated against published cognitive psychology literature on media multitasking, continuous performance attention tasks (SART), and screen-induced sleep degradation"*), the dataset is synthetic and conclusions describe this mathematical simulation rather than real clinical patients.
* **Excluded from `X` (`3`):** `participant_id` (ID), `sustained_attention_span_sec` ($r = 0.999999$ target leakage), and `bedtime_scroll_min` (replaced by `bedtime_scroll_hours`).
* **Input Matrix `X` (`20` features):** `12` original numeric + `3` engineered (`daily_estimated_swipes`, `bedtime_scroll_hours`, `short_form_ratio`) + `5` one-hot binary columns (`drop_first=True`: 3 platform dummies vs. `Instagram Reels`, and 2 gender dummies vs. `Female`), exported cleanly by Stage 1 to `data/cleaned_engineered_data.csv`.

---

## 🗂️ Repository Structure

```
ML_PROJECT/
├── data/
│   ├── kaggle_data.csv                           # Raw Kaggle cohort (9,000 x 19)
│   ├── kaggle_metadata.json                      # Croissant provenance
│   └── cleaned_engineered_data.csv               # Prepared 20 X + 2 Y matrix exported by Stage 1
├── pipeline/                                     # Clean 4-part chronological workflow
│   ├── 1_obtain_scrub_explore.ipynb              # Stage 1: Obtain, Scrub, 20 X Export & Explore
│   ├── 2_baseline_models_and_tuning.ipynb        # Stage 2: Dummy, LogReg, SVM RBF, RF + CV & Appraisal
│   ├── 3_voting_and_ablation.ipynb               # Stage 3: VotingClassifier (Hard vs Soft) & Ablation Studies
│   └── 4_global_pipeline_summary.ipynb           # Stage 4: Global Pipeline Summary & Final Conclusions
├── final_project/
│   ├── figures/                                  # Clean figures (fig1..fig4, fig6..fig9, nb2 tuning)
│   ├── models/                                   # Saved .joblib models & pipeline_metrics.json
│   ├── presentation/index.html                   # 9-Slide Interactive Presentation + Live Trained RF
│   └── report/REPORT.md                          # Formal 5-Page Academic Report (with Figures, No Code)
├── GUION_PRESENTACION.md                         # Complete Spanish Slide-by-Slide Script & Q&A Defense Guide
├── Project Instructions (teacher).pdf
├── README.md
├── requirements.txt
└── run_experiments.py                            # End-to-end CLI reproduction script
```

---

## 🏆 Key Verified Findings (`Test Set`, $N = 1,800$, Evaluated via `Macro F1`)

> *Metric Policy:* Because the `Acute` class represents only `1.17%` of users (Accuracy Paradox: `Dummy` achieves `42.94%` Accuracy with `0/21` `Acute` detections and `0.1502` Macro F1), we reject Accuracy and evaluate strictly with **Macro F1** plus `Acute` recall/precision.

| Model | Macro F1 | Acute Precision | Acute Recall (`21` cases) | Jump Errors $\ge 2$ |
|---|---|---|---|---|
| **Dummy Baseline (`most_frequent`)** | 0.1502 | 0.00 | 0.0% (`0/21`) | — |
| **Logistic Regression (`C=100.0`)** | 0.8690 | 0.81 | 81.0% (`17/21`) | **0** |
| **SVM RBF (`C=5.0, gamma=0.01`)** | 0.8379 | 0.76 | 61.9% (`13/21`) | **0** |
| **Random Forest (`depth=14, leaf=3`)** | **0.9246** | **1.00** | **85.7% (`18/21`)** | **0** |
| **Voting Classifier (`Hard`)** | 0.8851 | 0.94 | 76.2% (`16/21`) | **0** |
| **Voting Classifier (`Soft`)** | 0.8829 | 0.89 | 76.2% (`16/21`) | **0** |

* **Ablation & Interpretability:** Adding the 4 neuro-fatigue indicators boosts Random Forest Macro F1 from `0.7938` (`Causal Habits Only 16`) to **`0.9246`** (`Full Model 20`), while on the clean 4-feature fatigue subset (`Fatigue Metrics Only 4`) `Soft Voting` (`0.9091`) beats `Random Forest` (`0.8847`).

### Quick-Start Reproduction
```bash
pip install -r requirements.txt
python run_experiments.py
```
