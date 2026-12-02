# Project Proposal: Short-Form Media Habits & Cognitive Performance

## Objective & Hypothesis

The aim would be to investigate the relationship between daily short-form media habits (such as screen time, swipe frequency, and bedtime scrolling) and human cognitive performance.

We hypothesize that usage patterns, combined with neuro-fatigue indicators, can accurately classify an individual’s cognitive decay severity tier using supervised learning models such as Logistic Regression. Furthermore, we will evaluate whether continuous attention retention percentage can be reliably predicted via regularized linear and polynomial regression.

## Dataset & Provenance Facts

* **Source:** [Kaggle - Brain Rot: Short-Form Video and Attention Span](https://www.kaggle.com/datasets/samartalwar/brain-rot-short-form-video-and-attention-span)
* **Metadata & Specification:** Loaded from `kaggle_metadata.json` and `kaggle_data.csv` (9,000 participant records, CC BY-SA 4.0).
* **Key Fact 1 (Schema & Cohort Metrics):** The dataset maps 9,000 records across 19 features covering daily short-form exposure (`daily_short_form_hours`, `avg_clip_duration_sec`, `swipes_per_minute`, `scroll_sessions_day`, `bedtime_scroll_min`), biophysical/sleep markers (`total_sleep_hours`, `multitasking_score`, `total_screen_time_hours`), neuro-fatigue markers (`task_switch_latency_sec`, `brain_fog_score`, `dopamine_burnout_index`, `working_memory_score`), and ground-truth cognitive outcomes: continuous `sustained_attention_span_sec` (and `attention_retention_pct`), plus multi-class `cognitive_decay_tier` (4 tiers).
* **Key Fact 2 (Data Generation & Teacher Feedback Addressal):** According to the Croissant metadata specification, the data was **synthesized through non-linear psychophysical differential equations** calibrated against published cognitive psychology literature on media multitasking, continuous performance attention tasks (SART benchmarks: baseline focused span 90–180s, micro-pacing degradation down to sub-15s windows), and screen-induced sleep degradation. **As required by the teacher's feedback, we explicitly declare that this dataset is synthetic**, and consequently all empirical findings, predictive models, and conclusions describe the dynamics of this calibrated psychophysical model rather than direct clinical observations of real human subjects.

## Teacher Feedback

> **Status:** Acceptable.
>
> The topic is fresh and the dataset recent, so few solutions exist to copy. First check how the data was produced and how “attention span” is measured, because if it is synthetic, state clearly that your conclusions say nothing about real people.
>
> **Resolution:** Fully addressed via Key Fact 2 above and detailed in the formal project report and presentation.

---

## Course Scope & Practicals (P1 – P11 & Good Practices)

As practiced in the course laboratory notebooks (`P1` through `P11`) and *Good Practices for Projects.pdf*:
* **Good Practices:** Fixed `RANDOM_SEED = 42`, stratified 80/20 Train/Test split right after loading data, `StandardScaler` fit on Train only, `DummyRegressor` / `DummyClassifier` baselines, hyperparameters tuned via 5-fold Cross-Validation (`GridSearchCV` / `ShuffleSplit`) on Train only, and `MAE` metric justification for kept outliers.
* **P1 & P2:** `LinearRegression` (Multiple Linear Regression), `PolynomialFeatures` (degree 2), and Feature Normalization (`StandardScaler`).
* **P3:** `LogisticRegression` (Binary and Multi-class One-vs-Rest / Multinomial) and Confusion Matrix evaluation.
* **P4:** Regularization (`Ridge` $L_2$, `Lasso` $L_1$, and `LogisticRegression(penalty='l2')`) tuned via Cross-Validation on Train.
* **P5:** Probabilities, Bayesian Update, and `GaussianNB` with `ShuffleSplit` cross-validation.
* **P8:** Support Vector Machines (`SVC` with Linear and RBF kernels, `GridSearchCV`) and `KNeighborsClassifier` (k-NN).
* **P9–P10:** Information Theory (`criterion='entropy'`), `DecisionTreeClassifier` / `DecisionTreeRegressor`, `VotingClassifier`, `BaggingClassifier`, `RandomForestClassifier`, `AdaBoostRegressor`, and `GradientBoostingRegressor`.
* **P11:** Density Estimation & Expectation-Maximization (`GaussianMixture` generative classifier per class).

All algorithms and data transformations are strictly developed at the level practiced in these laboratory sessions to ensure authentic student-level execution.

## Project Execution & Deliverables Instructions

1. **Base Guidelines:** Resolve the entire project strictly following the instructions, criteria, and information provided in the **PDF named `Project Instructions (teacher).pdf`**.
2. **Final Presentation:** Create a final presentation in an **interactive web format** (e.g., HTML/CSS/JS or single-file React app) showcasing the findings, visualizations, and model results.
3. **Directory Structure & Clean Grouping:**
   * **`data/`:** Raw Kaggle dataset (`kaggle_data.csv`) and provenance schema (`kaggle_metadata.json`).
   * **`follow_ups/`:** Dedicated folder grouping staged milestone progress:
     * **`follow_ups/followup_1_dec4/`:** Milestone 1 progress (*Obtain, Scrub, Explore*, team roles, candidate models).
     * **`follow_ups/followup_2_dec11/`:** Milestone 2 progress (*Model, iNterpret*, metaparameter tuning, critical appraisal, ablation study).
   * **`final_project/`:** Master deliverables, comprehensive academic report (`REPORT.md`), end-to-end master notebook (`end_to_end_pipeline.ipynb`), and the interactive web presentation (`presentation/index.html`).

---

## Detailed Teacher Specifications for Follow-up Sessions

### For the Follow up #1 Session:
* **1. Team Organization:** You should have already met with the rest of your team, and have established the way you plan to work together (roles, communication, meeting cadence, task distribution between Guillem and Abril).
* **2. Data Ingestion & Exploration:** You should have downloaded the data, and have done some initial data exploration (summary statistics, distributions, platform comparisons).
* **3. Data Scrubbing & Preparation:** You should have done any data cleaning / preparation (missing value auditing, feature encoding, scaling, train/test splitting).
* **4. Model Scoping:** You should have a clear idea about what models you would like to use to tackle the problem in hand (selecting appropriate supervised regressors and classifiers strictly from classroom practicals P1–P10).

### For the Follow up #2 Session:
* **1. Model Implementation & Preliminary Results:** You should have implemented at least one model, and have some preliminary results (e.g., baseline Linear Regression and Logistic Regression).
* **2. Metaparameter Exploration:** You should have explored metaparameters for the model of your choice (e.g., Ridge/Lasso regularization $\alpha$, Decision Tree `max_depth`, SVM kernels/$C$, Random Forest ensemble size).
* **3. Critical Analysis & Appraisal:** You should have analysed your results, and critically appraised the outcomes. *Do they make sense?* (Assessing non-linearity, error distributions, clinical/behavioral coherence, platform invariance).
* **4. Further Experiments & Ablation Studies:** You should decide whether you need to do more experiments with different models, or further ablation studies to understand better how your model works (isolating the impact of micro-pacing swipe velocity vs passive exposure hours).

---

## Project Timeline & Milestones (OSEMN Framework)

Use the following breakdown to structure the deliverables and content for each follow-up session:

### Milestone 0: Decide on a project *(by Nov 4)*
* **1. Obtain:** *Obtain (collect, generate) high quality data and required annotations.*
  * **Tools/Tech:** MySQL, PostgresSQL, MongoDB | Text, images, audio, documents | Distributed storage: Hadoops, Apache Spark/Flink.

### Milestone 1: Follow up #1 *(Dec 4)*
*(Must include progress up to this vertical line: Obtain + Scrub + Explore)*

* **2. Scrub:** *Examine, clean, complete, augment and prepare data.*
  * **Tools/Tech:** Python, Python Pandas, Distributed processing, Map Reduce.
* **3. Explore:** *Understand what kind of patterns exist in your data.*
  * **Tools/Tech:** Python (Numpy, Matplotlib, Pandas, Scipy), Statistics, Visualisation.

### Milestone 2: Follow up #2 *(Dec 11)*
*(Must include progress up to this vertical line: Model + iNterpret)*

* **4. Model:** *Create predictive models.*
  * **Tools/Tech:** Machine learning, Python (Sci-Kit Learn), Algebra lineal.
* **5. iNterpret:** *Evaluate your models, make predictions using your models, explain your findings.*
  * **Tools/Tech:** Visualisation (Matplotlib, Seaborn), Communication: Presentations & Reports.