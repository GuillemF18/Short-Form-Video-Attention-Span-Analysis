"""
run_experiments.py
==================
Reproducible Machine Learning pipeline built strictly with the algorithms,
workflows, and project good practices from P1 through P11 and course lectures.

Good Practices Applied (from Good Practices for Projects.pdf):
- Fixed RANDOM_SEED = 42 for reproducibility.
- Stratified Train / Test split (80/20) done immediately; Test is kept untouched until final evaluation.
- StandardScaler fitted on Train ONLY, then applied to Test.
- Hyperparameters tuned via 5-fold Cross-Validation (GridSearchCV / cross_validate) on Train ONLY.
- DummyRegressor & DummyClassifier baselines included to verify meaningful learning.
- MAE reported alongside R2 because outliers in extreme usage are kept intentionally.

Official Hypotheses Tested:
1. Classification: Usage patterns + neuro-fatigue indicators classify Cognitive Decay Severity Tier
   via supervised models such as Logistic Regression [P3/P4].
2. Regression: Continuous Attention Retention (%) can be predicted via Regularized Linear [P4]
   and Polynomial Regression [P2], compared against tree/boosting ensembles [P9-P10].
"""

import os
import glob
import json
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, ShuffleSplit, cross_val_score
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    VotingClassifier, BaggingClassifier, RandomForestClassifier,
    AdaBoostRegressor, GradientBoostingRegressor
)
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, f1_score, confusion_matrix
)

RANDOM_SEED = 42

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans, Arial, Helvetica'
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8


def save_fig(fig, filename):
    """
    Routes figures strictly according to milestone scope:
    - fig1 to fig5: Milestone 1 (Obtain, Scrub, Explore) -> followup_1_dec4 + final_project
    - fig6 to fig9: Milestone 2 (Model, iNterpret) -> followup_2_dec11 + final_project
    """
    destinations = [
        'final_project/figures',
        'final_project/presentation/assets'
    ]
    num = int(filename.split('_')[0].replace('fig', ''))
    if num <= 5:
        destinations.append('follow_ups/followup_1_dec4/figures')
    else:
        destinations.append('follow_ups/followup_2_dec11/figures')

    for d in destinations:
        os.makedirs(d, exist_ok=True)
        fig.savefig(os.path.join(d, filename), dpi=180)
    plt.close(fig)


def fit_gmm_classifier(X_tr, y_tr, classes, n_components=2):
    """P11: Generative classifier fitting one GaussianMixture (EM) per class."""
    models = {}
    priors = {}
    for c in classes:
        X_c = X_tr[y_tr == c]
        n_comp = min(n_components, max(1, len(X_c) // 25))
        gmm = GaussianMixture(n_components=n_comp, covariance_type='diag', random_state=RANDOM_SEED)
        gmm.fit(X_c)
        models[c] = gmm
        priors[c] = np.log(len(X_c) / len(X_tr))
    return models, priors


def predict_gmm_classifier(models, priors, classes, X_eval):
    log_probs = np.column_stack([models[c].score_samples(X_eval) + priors[c] for c in classes])
    idx = np.argmax(log_probs, axis=1)
    return np.array([classes[i] for i in idx])


def main():
    print("=============================================================")
    print("ML Project: Short-Form Media & Cognitive Performance")
    print("Strictly using P1-P11 Practicals & Good Practices Guidelines")
    print("=============================================================\n")

    # 1. Load Data
    data_candidates = ['data/kaggle_data.csv', 'kaggle_data.csv', '../data/kaggle_data.csv']
    data_path = next((p for p in data_candidates if os.path.exists(p)), 'data/kaggle_data.csv')
    df = pd.read_csv(data_path)
    print(f"[1] Loaded dataset from '{data_path}': {df.shape[0]} rows, {df.shape[1]} columns")

    # 2. Scrub & Feature Engineering (P1 & P2)
    missing = df.isnull().sum()
    print("    Missing values found:", int(missing.sum()))
    print("    Duplicate participant IDs:", int(df.duplicated(subset=['participant_id']).sum()))

    df_clean = df.copy()
    df_clean['daily_estimated_swipes'] = df_clean['swipes_per_minute'] * (df_clean['daily_short_form_hours'] * 60.0)
    df_clean['bedtime_scroll_hours'] = df_clean['bedtime_scroll_min'] / 60.0
    df_clean['short_form_ratio'] = df_clean['daily_short_form_hours'] / (df_clean['total_screen_time_hours'] + 1e-5)

    # Ensure clean output folders
    dirs = [
        'data',
        'follow_ups/followup_1_dec4/data',
        'follow_ups/followup_1_dec4/figures',
        'follow_ups/followup_2_dec11/data',
        'follow_ups/followup_2_dec11/figures',
        'final_project/data',
        'final_project/figures',
        'final_project/presentation/assets',
        'final_project/models'
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)

    # Clear stale joblib files
    for old_m in glob.glob('final_project/models/*.joblib'):
        os.remove(old_m)

    df_clean.to_csv('final_project/data/cleaned_engineered_data.csv', index=False)
    df_clean.to_csv('follow_ups/followup_1_dec4/data/cleaned_engineered_data.csv', index=False)
    df_clean.to_csv('follow_ups/followup_2_dec11/data/cleaned_engineered_data.csv', index=False)

    tier_order = [
        'Normal / Intact Focus',
        'Mild Attentional Strain',
        'Severe Focus Fragmentation',
        'Acute Brain Rot / Executive Burnout'
    ]
    tier_counts = df['cognitive_decay_tier'].value_counts().reindex(tier_order).to_dict()
    print("    Class distribution:", tier_counts)

    # 3. Feature Selection & Stratified Train/Test Split (Good Practices PDF)
    feature_cols = [
        'age', 'daily_short_form_hours', 'avg_clip_duration_sec',
        'swipes_per_minute', 'scroll_sessions_day', 'bedtime_scroll_min',
        'total_sleep_hours', 'multitasking_score', 'total_screen_time_hours',
        'working_memory_score', 'task_switch_latency_sec', 'brain_fog_score',
        'dopamine_burnout_index', 'daily_estimated_swipes',
        'bedtime_scroll_hours', 'short_form_ratio'
    ]

    df_encoded = pd.get_dummies(df_clean, columns=['primary_platform', 'gender'], drop_first=True)
    all_features = feature_cols + [c for c in df_encoded.columns if c.startswith('primary_platform_') or c.startswith('gender_')]

    X = df_encoded[all_features].values
    y_reg = df_encoded['attention_retention_pct'].values
    y_clf = df_encoded['cognitive_decay_tier'].values

    # Split immediately; NEVER inspect or tune on Test
    X_train_raw, X_test_raw, y_reg_train, y_reg_test, y_clf_train, y_clf_test = train_test_split(
        X, y_reg, y_clf, test_size=0.2, random_state=RANDOM_SEED, stratify=y_clf
    )

    # Fit StandardScaler on Train ONLY (Good Practices + P2)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)
    print(f"\n[3] Stratified Split: Train = {X_train.shape[0]}, Test = {X_test.shape[0]} (Scaler fit on Train only)")

    # =============================================================
    # REGRESSION MODELS (Target: attention_retention_pct %)
    # Strictly P1, P2, P4, P9-P10 + DummyRegressor (Good Practices)
    # =============================================================
    print("\n--- Regression Models (Good Practices + P1, P2, P4, P9-P10) ---")

    reg_models = {}
    reg_results = {}

    # 0. Dummy Baseline (Good Practices PDF)
    dummy_reg = DummyRegressor(strategy='mean').fit(X_train, y_reg_train)
    dummy_pred = dummy_reg.predict(X_test)
    reg_results['Dummy Baseline (Mean)'] = {
        'Test R2': round(float(r2_score(y_reg_test, dummy_pred)), 4),
        'Test MAE (%)': round(float(mean_absolute_error(y_reg_test, dummy_pred)), 2)
    }

    # 1. Multiple Linear Regression (OLS) [P1/P2]
    lr = LinearRegression().fit(X_train, y_reg_train)
    lr_pred = lr.predict(X_test)
    reg_models['lr'] = lr
    reg_results['Linear Regression (OLS) [P1/P2]'] = {
        'Test R2': round(float(r2_score(y_reg_test, lr_pred)), 4),
        'Test MAE (%)': round(float(mean_absolute_error(y_reg_test, lr_pred)), 2)
    }

    # 2. Polynomial Regression (Degree 2) [P2/P4] across all standardized features
    poly = PolynomialFeatures(degree=2, include_bias=False)
    X_train_poly = poly.fit_transform(X_train)
    X_test_poly = poly.transform(X_test)

    poly_ols = LinearRegression().fit(X_train_poly, y_reg_train)
    poly_ols_pred = poly_ols.predict(X_test_poly)
    reg_results['Polynomial Regression (deg 2) [P2]'] = {
        'Test R2': round(float(r2_score(y_reg_test, poly_ols_pred)), 4),
        'Test MAE (%)': round(float(mean_absolute_error(y_reg_test, poly_ols_pred)), 2)
    }

    # 3. Regularized Ridge (L2) tuned via 5-fold GridSearchCV on Train ONLY [P4 + Lecture 4]
    ridge_grid = GridSearchCV(
        Ridge(), {'alpha': [0.01, 0.1, 1.0, 10.0, 50.0, 100.0]},
        cv=5, scoring='neg_mean_absolute_error'
    ).fit(X_train, y_reg_train)
    best_ridge = ridge_grid.best_estimator_
    ridge_pred = best_ridge.predict(X_test)
    reg_models['ridge'] = best_ridge
    reg_results[f"Ridge L2 (alpha={ridge_grid.best_params_['alpha']}) [P4]"] = {
        'Test R2': round(float(r2_score(y_reg_test, ridge_pred)), 4),
        'Test MAE (%)': round(float(mean_absolute_error(y_reg_test, ridge_pred)), 2)
    }

    # 4. Regularized Polynomial (deg 2 + Ridge L2) [P2 + P4]
    poly_ridge_grid = GridSearchCV(
        Ridge(), {'alpha': [1.0, 10.0, 50.0, 100.0]},
        cv=5, scoring='neg_mean_absolute_error'
    ).fit(X_train_poly, y_reg_train)
    best_poly_ridge = poly_ridge_grid.best_estimator_
    poly_ridge_pred = best_poly_ridge.predict(X_test_poly)
    reg_models['poly_ridge'] = best_poly_ridge
    reg_results[f"Poly deg 2 + Ridge (a={poly_ridge_grid.best_params_['alpha']}) [P2/P4]"] = {
        'Test R2': round(float(r2_score(y_reg_test, poly_ridge_pred)), 4),
        'Test MAE (%)': round(float(mean_absolute_error(y_reg_test, poly_ridge_pred)), 2)
    }

    # 5. Lasso (L1) tuned via 5-fold GridSearchCV on Train ONLY [P4 + Lecture 4]
    lasso_grid = GridSearchCV(
        Lasso(max_iter=3000, random_state=RANDOM_SEED), {'alpha': [0.005, 0.01, 0.05, 0.1, 0.5]},
        cv=5, scoring='neg_mean_absolute_error'
    ).fit(X_train, y_reg_train)
    best_lasso = lasso_grid.best_estimator_
    lasso_pred = best_lasso.predict(X_test)
    reg_results[f"Lasso L1 (alpha={lasso_grid.best_params_['alpha']}) [P4]"] = {
        'Test R2': round(float(r2_score(y_reg_test, lasso_pred)), 4),
        'Test MAE (%)': round(float(mean_absolute_error(y_reg_test, lasso_pred)), 2)
    }

    # 6. Decision Tree Regressor (max_depth tuned via CV) [P9-P10]
    dt_reg_grid = GridSearchCV(
        DecisionTreeRegressor(random_state=RANDOM_SEED),
        {'max_depth': [3, 5, 7, 9], 'min_samples_leaf': [10, 20]},
        cv=5, scoring='neg_mean_absolute_error'
    ).fit(X_train, y_reg_train)
    best_dt_reg = dt_reg_grid.best_estimator_
    dt_reg_pred = best_dt_reg.predict(X_test)
    reg_results[f"Decision Tree Reg (d={dt_reg_grid.best_params_['max_depth']}) [P9]"] = {
        'Test R2': round(float(r2_score(y_reg_test, dt_reg_pred)), 4),
        'Test MAE (%)': round(float(mean_absolute_error(y_reg_test, dt_reg_pred)), 2)
    }

    # 7. AdaBoost Regressor [P10]
    ada_reg = AdaBoostRegressor(
        estimator=DecisionTreeRegressor(max_depth=5, random_state=RANDOM_SEED),
        n_estimators=50, learning_rate=0.5, random_state=RANDOM_SEED
    ).fit(X_train, y_reg_train)
    ada_pred = ada_reg.predict(X_test)
    reg_results['AdaBoost Regressor [P10]'] = {
        'Test R2': round(float(r2_score(y_reg_test, ada_pred)), 4),
        'Test MAE (%)': round(float(mean_absolute_error(y_reg_test, ada_pred)), 2)
    }

    # 8. Gradient Boosting Regressor [P10]
    gbr = GradientBoostingRegressor(
        n_estimators=100, max_depth=4, learning_rate=0.1, random_state=RANDOM_SEED
    ).fit(X_train, y_reg_train)
    gbr_pred = gbr.predict(X_test)
    reg_models['gbr'] = gbr
    reg_results['Gradient Boosting Reg [P10]'] = {
        'Test R2': round(float(r2_score(y_reg_test, gbr_pred)), 4),
        'Test MAE (%)': round(float(mean_absolute_error(y_reg_test, gbr_pred)), 2)
    }

    for k, v in reg_results.items():
        print(f"  {k:<42} -> Test R2: {v['Test R2']:.4f} | MAE: {v['Test MAE (%)']:.2f}%")

    # =============================================================
    # CLASSIFICATION MODELS (Target: cognitive_decay_tier)
    # Strictly P3, P4, P5, P8, P9, P10, P11 + DummyClassifier
    # =============================================================
    print("\n--- Classification Models (Good Practices + P3, P4, P5, P8, P9, P10, P11) ---")

    clf_results = {}
    clf_preds = {}

    # 0. Dummy Baseline (Good Practices PDF)
    dummy_clf = DummyClassifier(strategy='most_frequent').fit(X_train, y_clf_train)
    dummy_c_pred = dummy_clf.predict(X_test)
    clf_results['Dummy Baseline (Most Freq)'] = {
        'Accuracy': round(float(accuracy_score(y_clf_test, dummy_c_pred)), 4),
        'Macro F1': round(float(f1_score(y_clf_test, dummy_c_pred, average='macro')), 4)
    }

    # 1. Logistic Regression (L2 regularized, tuned C via 5-fold CV on Train) [P3/P4]
    lr_clf_grid = GridSearchCV(
        LogisticRegression(penalty='l2', max_iter=2000, random_state=RANDOM_SEED),
        {'C': [0.1, 1.0, 10.0]},
        cv=5, scoring='f1_macro'
    ).fit(X_train, y_clf_train)
    log_reg = lr_clf_grid.best_estimator_
    log_pred = log_reg.predict(X_test)
    clf_preds['Logistic Regression [P3/P4]'] = log_pred
    clf_results[f"Logistic Regression (C={lr_clf_grid.best_params_['C']}) [P3/P4]"] = {
        'Accuracy': round(float(accuracy_score(y_clf_test, log_pred)), 4),
        'Macro F1': round(float(f1_score(y_clf_test, log_pred, average='macro')), 4)
    }

    # 2. Gaussian Naive Bayes + ShuffleSplit CV check [P5]
    cv_ss = ShuffleSplit(n_splits=5, test_size=0.25, random_state=RANDOM_SEED)
    nb_cv_scores = cross_val_score(GaussianNB(), X_train, y_clf_train, cv=cv_ss)
    nb = GaussianNB().fit(X_train, y_clf_train)
    nb_pred = nb.predict(X_test)
    clf_results['Gaussian Naive Bayes [P5]'] = {
        'Accuracy': round(float(accuracy_score(y_clf_test, nb_pred)), 4),
        'Macro F1': round(float(f1_score(y_clf_test, nb_pred, average='macro')), 4),
        'CV Mean Acc': round(float(nb_cv_scores.mean()), 4)
    }

    # 3. k-Nearest Neighbors (k-NN) [P8]
    knn_grid = GridSearchCV(
        KNeighborsClassifier(),
        {'n_neighbors': [5, 9, 15]},
        cv=5, scoring='f1_macro'
    ).fit(X_train, y_clf_train)
    knn_clf = knn_grid.best_estimator_
    knn_pred = knn_clf.predict(X_test)
    clf_results[f"k-NN (k={knn_grid.best_params_['n_neighbors']}) [P8]"] = {
        'Accuracy': round(float(accuracy_score(y_clf_test, knn_pred)), 4),
        'Macro F1': round(float(f1_score(y_clf_test, knn_pred, average='macro')), 4)
    }

    # 4. SVM Linear & RBF tuned via GridSearchCV on Train [P8]
    svc_lin_grid = GridSearchCV(
        SVC(kernel='linear', random_state=RANDOM_SEED),
        {'C': [0.5, 1.0, 5.0]},
        cv=3, scoring='f1_macro'
    ).fit(X_train, y_clf_train)
    svc_lin = svc_lin_grid.best_estimator_
    svc_lin_pred = svc_lin.predict(X_test)
    clf_results[f"SVM Linear (C={svc_lin_grid.best_params_['C']}) [P8]"] = {
        'Accuracy': round(float(accuracy_score(y_clf_test, svc_lin_pred)), 4),
        'Macro F1': round(float(f1_score(y_clf_test, svc_lin_pred, average='macro')), 4)
    }

    svc_rbf_grid = GridSearchCV(
        SVC(kernel='rbf', random_state=RANDOM_SEED),
        {'C': [1.0, 5.0, 10.0]},
        cv=3, scoring='f1_macro'
    ).fit(X_train, y_clf_train)
    svc_rbf = svc_rbf_grid.best_estimator_
    svc_rbf_pred = svc_rbf.predict(X_test)
    clf_results[f"SVM RBF (C={svc_rbf_grid.best_params_['C']}) [P8]"] = {
        'Accuracy': round(float(accuracy_score(y_clf_test, svc_rbf_pred)), 4),
        'Macro F1': round(float(f1_score(y_clf_test, svc_rbf_pred, average='macro')), 4)
    }

    # 5. Decision Tree (Entropy criterion + GridSearchCV depth pruning) [P9]
    tree_grid = GridSearchCV(
        DecisionTreeClassifier(criterion='entropy', random_state=RANDOM_SEED),
        {'max_depth': [3, 5, 7], 'min_samples_leaf': [10, 20]},
        cv=5, scoring='f1_macro'
    ).fit(X_train, y_clf_train)
    tree_clf = tree_grid.best_estimator_
    tree_pred = tree_clf.predict(X_test)
    clf_preds['Decision Tree [P9]'] = tree_pred
    clf_results[f"Decision Tree (d={tree_grid.best_params_['max_depth']}) [P9]"] = {
        'Accuracy': round(float(accuracy_score(y_clf_test, tree_pred)), 4),
        'Macro F1': round(float(f1_score(y_clf_test, tree_pred, average='macro')), 4)
    }

    # 6. Voting Classifier (LogReg + GNB + DecisionTree) [P10]
    voting_clf = VotingClassifier(
        estimators=[
            ('lr', LogisticRegression(C=lr_clf_grid.best_params_['C'], max_iter=2000, random_state=RANDOM_SEED)),
            ('nb', GaussianNB()),
            ('dt', DecisionTreeClassifier(criterion='entropy', max_depth=tree_grid.best_params_['max_depth'], random_state=RANDOM_SEED))
        ],
        voting='soft'
    ).fit(X_train, y_clf_train)
    voting_pred = voting_clf.predict(X_test)
    clf_results['Voting Classifier (Soft) [P10]'] = {
        'Accuracy': round(float(accuracy_score(y_clf_test, voting_pred)), 4),
        'Macro F1': round(float(f1_score(y_clf_test, voting_pred, average='macro')), 4)
    }

    # 7. Bagging Classifier [P10]
    bag_clf = BaggingClassifier(
        estimator=DecisionTreeClassifier(criterion='entropy', max_depth=7, random_state=RANDOM_SEED),
        n_estimators=50, max_samples=0.8, random_state=RANDOM_SEED
    ).fit(X_train, y_clf_train)
    bag_pred = bag_clf.predict(X_test)
    clf_results['Bagging Classifier [P10]'] = {
        'Accuracy': round(float(accuracy_score(y_clf_test, bag_pred)), 4),
        'Macro F1': round(float(f1_score(y_clf_test, bag_pred, average='macro')), 4)
    }

    # 8. Random Forest Classifier [P10]
    rf_clf = RandomForestClassifier(
        n_estimators=100, criterion='entropy', max_depth=10, min_samples_leaf=5,
        random_state=RANDOM_SEED
    ).fit(X_train, y_clf_train)
    rf_pred = rf_clf.predict(X_test)
    clf_preds['Random Forest [P10]'] = rf_pred
    clf_results['Random Forest Classifier [P10]'] = {
        'Accuracy': round(float(accuracy_score(y_clf_test, rf_pred)), 4),
        'Macro F1': round(float(f1_score(y_clf_test, rf_pred, average='macro')), 4)
    }

    # 9. Generative EM / GaussianMixture Classifier per Class [P11]
    gmm_models, gmm_priors = fit_gmm_classifier(X_train, y_clf_train, tier_order, n_components=2)
    gmm_pred = predict_gmm_classifier(gmm_models, gmm_priors, tier_order, X_test)
    clf_results['GMM (EM Generative) [P11]'] = {
        'Accuracy': round(float(accuracy_score(y_clf_test, gmm_pred)), 4),
        'Macro F1': round(float(f1_score(y_clf_test, gmm_pred, average='macro')), 4)
    }

    for k, v in clf_results.items():
        print(f"  {k:<42} -> Accuracy: {v['Accuracy']*100:.2f}% | Macro F1: {v['Macro F1']:.4f}")

    # Confusion matrices
    clf_confusion_matrices = {
        'Logistic Regression [P3/P4]': confusion_matrix(y_clf_test, log_pred, labels=tier_order).tolist(),
        'Decision Tree [P9]': confusion_matrix(y_clf_test, tree_pred, labels=tier_order).tolist(),
        'Random Forest Classifier [P10]': confusion_matrix(y_clf_test, rf_pred, labels=tier_order).tolist()
    }

    # Feature importances from Gradient Boosting (Reg) & Random Forest (Clf) [P10]
    rf_feat_imp = sorted(zip(all_features, rf_clf.feature_importances_), key=lambda x: x[1], reverse=True)

    # =============================================================
    # ABLATION STUDIES (using P10 GradientBoostingRegressor & RandomForestClassifier)
    # =============================================================
    print("\n--- Ablation Studies (P10 Ensembles) ---")
    behavioral_indices = [i for i, f in enumerate(all_features) if f in [
        'daily_short_form_hours', 'avg_clip_duration_sec', 'swipes_per_minute',
        'scroll_sessions_day', 'bedtime_scroll_min', 'daily_estimated_swipes',
        'bedtime_scroll_hours', 'short_form_ratio', 'total_screen_time_hours'
    ]]
    fatigue_indices = [i for i, f in enumerate(all_features) if f in [
        'total_sleep_hours', 'multitasking_score', 'working_memory_score',
        'task_switch_latency_sec', 'brain_fog_score', 'dopamine_burnout_index'
    ]]
    no_bedtime_indices = [i for i, f in enumerate(all_features) if f not in ['bedtime_scroll_min', 'bedtime_scroll_hours']]
    no_swipes_indices = [i for i, f in enumerate(all_features) if f not in ['swipes_per_minute', 'daily_estimated_swipes']]

    ablation_experiments = {
        'Full Feature Set': list(range(len(all_features))),
        'Behavioral Metrics Only': behavioral_indices,
        'Fatigue Metrics Only': fatigue_indices,
        'Without Bedtime Scrolling': no_bedtime_indices,
        'Without Swipe Velocity': no_swipes_indices
    }

    ablation_results = {}
    for name, indices in ablation_experiments.items():
        gbr_sub = GradientBoostingRegressor(n_estimators=80, max_depth=4, learning_rate=0.1, random_state=RANDOM_SEED)
        gbr_sub.fit(X_train[:, indices], y_reg_train)
        sub_r2 = r2_score(y_reg_test, gbr_sub.predict(X_test[:, indices]))

        rf_clf_sub = RandomForestClassifier(n_estimators=80, criterion='entropy', max_depth=10, random_state=RANDOM_SEED).fit(X_train[:, indices], y_clf_train)
        sub_f1 = f1_score(y_clf_test, rf_clf_sub.predict(X_test[:, indices]), average='macro')

        ablation_results[name] = {
            'Regression R2': round(float(sub_r2), 4),
            'Classification Macro F1': round(float(sub_f1), 4)
        }
        print(f"  {name:<30} -> Reg R2: {sub_r2:.4f} | Clf Macro F1: {sub_f1:.4f}")

    # =============================================================
    # SAVE MODELS & METRICS
    # =============================================================
    joblib.dump(lr, 'final_project/models/reg_linear_regression.joblib')
    joblib.dump(best_ridge, 'final_project/models/reg_ridge_regression.joblib')
    joblib.dump(gbr, 'final_project/models/reg_gradient_boosting.joblib')
    joblib.dump(log_reg, 'final_project/models/clf_logistic_regression.joblib')
    joblib.dump(tree_clf, 'final_project/models/clf_decision_tree_pruned.joblib')
    joblib.dump(rf_clf, 'final_project/models/clf_random_forest.joblib')

    summary_data = {
        'metadata': {
            'random_seed': RANDOM_SEED,
            'n_records': int(df.shape[0]),
            'n_features': int(len(all_features)),
            'train_size': int(X_train.shape[0]),
            'test_size': int(X_test.shape[0]),
            'continuous_target': 'attention_retention_pct (%)',
            'classification_target': 'cognitive_decay_tier (4 classes)'
        },
        'regression_benchmarks': reg_results,
        'classification_benchmarks': clf_results,
        'confusion_matrices': clf_confusion_matrices,
        'ablation_study': ablation_results,
        'feature_importance_top7': [(k, round(float(v), 4)) for k, v in rf_feat_imp[:7]]
    }

    with open('final_project/models/pipeline_metrics.json', 'w') as f:
        json.dump(summary_data, f, indent=2)
    with open('follow_ups/followup_2_dec11/pipeline_metrics.json', 'w') as f:
        json.dump(summary_data, f, indent=2)

    # =============================================================
    # GENERATE CLEAN, AUTHENTIC FIGURES
    # =============================================================
    print("\n--- Generating Clean Figures for Deliverables ---")

    # FIG 1: Distributions (Attention Retention % & Daily Hours)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.histplot(df['attention_retention_pct'], kde=True, color='#2563eb', bins=30, ax=axes[0])
    axes[0].set_title('Distribution of Attention Retention (%)', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Attention Retention (%)')
    axes[0].axvline(df['attention_retention_pct'].mean(), color='red', linestyle='--', label=f'Mean: {df["attention_retention_pct"].mean():.1f}%')
    axes[0].legend()

    sns.histplot(df['daily_short_form_hours'], kde=True, color='#7c3aed', bins=30, ax=axes[1])
    axes[1].set_title('Distribution of Daily Short-Form Usage (hours)', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Daily Hours')
    axes[1].axvline(df['daily_short_form_hours'].mean(), color='red', linestyle='--', label=f'Mean: {df["daily_short_form_hours"].mean():.1f}h')
    axes[1].legend()
    plt.tight_layout()
    save_fig(fig, 'fig1_distributions.png')

    # FIG 2: Boxplots by Tier (also illustrating outliers kept intentionally)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    tier_colors = ['#10b981', '#f59e0b', '#f97316', '#ef4444']
    sns.boxplot(data=df, x='cognitive_decay_tier', y='daily_short_form_hours', hue='cognitive_decay_tier', order=tier_order, palette=tier_colors, legend=False, ax=axes[0])
    axes[0].set_title('Daily Short-Form Hours by Cognitive Tier', fontsize=12, fontweight='bold')
    axes[0].tick_params(axis='x', rotation=18)
    axes[0].set_xlabel('')

    sns.boxplot(data=df, x='cognitive_decay_tier', y='bedtime_scroll_min', hue='cognitive_decay_tier', order=tier_order, palette=tier_colors, legend=False, ax=axes[1])
    axes[1].set_title('Bedtime Scrolling Minutes by Cognitive Tier', fontsize=12, fontweight='bold')
    axes[1].tick_params(axis='x', rotation=18)
    axes[1].set_xlabel('')
    plt.tight_layout()
    save_fig(fig, 'fig2_tiers_behavior_boxplots.png')

    # FIG 3: Platform Comparison
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.barplot(data=df, x='primary_platform', y='daily_short_form_hours', hue='primary_platform', palette='Blues_d', legend=False, ax=axes[0])
    axes[0].set_title('Average Daily Hours Across Platforms', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('')
    axes[0].set_ylabel('Daily Hours')

    sns.barplot(data=df, x='primary_platform', y='attention_retention_pct', hue='primary_platform', palette='Purples_d', legend=False, ax=axes[1])
    axes[1].set_title('Average Attention Retention (%) Across Platforms', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('')
    axes[1].set_ylabel('Attention Retention (%)')
    plt.tight_layout()
    save_fig(fig, 'fig3_platform_comparison.png')

    # FIG 4: Correlation Matrix Heatmap
    corr_cols = [
        'daily_short_form_hours', 'avg_clip_duration_sec', 'swipes_per_minute',
        'bedtime_scroll_min', 'total_sleep_hours', 'total_screen_time_hours',
        'working_memory_score', 'task_switch_latency_sec', 'brain_fog_score',
        'dopamine_burnout_index', 'attention_retention_pct'
    ]
    plt.figure(figsize=(10, 8))
    sns.heatmap(df[corr_cols].corr(), annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1, square=True)
    plt.title('Correlation Matrix (Practicals 1 & 2)', fontsize=13, fontweight='bold', pad=10)
    plt.tight_layout()
    save_fig(plt.gcf(), 'fig4_correlation_matrix.png')

    # FIG 5: Scatter & Polynomial Curve Fit (P1 vs P2 comparison)
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.scatterplot(
        data=df.sample(2000, random_state=RANDOM_SEED),
        x='daily_short_form_hours', y='attention_retention_pct',
        hue='cognitive_decay_tier', hue_order=tier_order, palette=tier_colors,
        alpha=0.6, s=30, ax=ax
    )
    sns.regplot(
        data=df.sample(2000, random_state=RANDOM_SEED),
        x='daily_short_form_hours', y='attention_retention_pct',
        scatter=False, order=2, color='#1e293b', line_kws={'label': 'Polynomial Fit (P2, deg=2)', 'linewidth': 2.5},
        ax=ax
    )
    ax.set_title('Attention Retention (%) Decay vs Daily Hours (Polynomial Fit - P2)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Daily Short-Form Hours')
    ax.set_ylabel('Attention Retention (%)')
    ax.legend(loc='upper right')
    plt.tight_layout()
    save_fig(fig, 'fig5_attention_decay_curve.png')

    # FIG 6: Model Benchmarks (excluding Dummy in zoom so differences are legible)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    reg_plot_keys = [k for k in reg_results.keys() if not k.startswith('Dummy')]
    r2_vals = [reg_results[k]['Test R2'] for k in reg_plot_keys]
    axes[0].barh(reg_plot_keys, r2_vals, color='#3b82f6')
    axes[0].set_xlabel('Test R² Score')
    axes[0].set_xlim(0.75, 1.0)
    axes[0].set_title('Regression Benchmark (P1, P2, P4, P9, P10)', fontsize=11, fontweight='bold')
    for i, v in enumerate(r2_vals):
        axes[0].text(v + 0.003, i, f'{v:.3f}', va='center', fontsize=8.5, fontweight='bold')

    clf_plot_keys = [k for k in clf_results.keys() if not k.startswith('Dummy')]
    f1_vals = [clf_results[k]['Macro F1'] for k in clf_plot_keys]
    axes[1].barh(clf_plot_keys, f1_vals, color='#10b981')
    axes[1].set_xlabel('Test Macro F1-Score')
    axes[1].set_xlim(0.65, 1.0)
    axes[1].set_title('Classification Benchmark (P3-P5, P8-P11)', fontsize=11, fontweight='bold')
    for i, v in enumerate(f1_vals):
        axes[1].text(v + 0.005, i, f'{v:.3f}', va='center', fontsize=8.5, fontweight='bold')
    plt.tight_layout()
    save_fig(fig, 'fig6_model_benchmarks.png')

    # FIG 7: Confusion Matrix of Best Model (Random Forest - P10)
    cm_arr = np.array(clf_confusion_matrices['Random Forest Classifier [P10]'])
    fig, ax = plt.subplots(figsize=(7, 6))
    short_labels = ['Normal', 'Mild', 'Severe', 'Acute']
    sns.heatmap(cm_arr, annot=True, fmt='d', cmap='Blues', xticklabels=short_labels, yticklabels=short_labels, ax=ax)
    ax.set_title('Confusion Matrix: Random Forest Classifier (P10)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Predicted Tier', fontweight='bold')
    ax.set_ylabel('Actual Tier', fontweight='bold')
    plt.tight_layout()
    save_fig(fig, 'fig7_confusion_matrix.png')

    # FIG 8: Feature Importance (P10)
    feat_names = [x[0].replace('_', ' ').title() for x in rf_feat_imp[:7]][::-1]
    feat_vals = [x[1] for x in rf_feat_imp[:7]][::-1]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(feat_names, feat_vals, color='#6366f1')
    ax.set_title('Feature Importance (Random Forest - P10)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Importance Score')
    for i, v in enumerate(feat_vals):
        ax.text(v + 0.01, i, f'{v*100:.1f}%', va='center', fontsize=9)
    plt.tight_layout()
    save_fig(fig, 'fig8_feature_importance.png')

    # FIG 9: Ablation Study
    fig, ax = plt.subplots(figsize=(10, 5))
    x_pos = np.arange(len(ablation_results))
    width = 0.35
    ax.bar(x_pos - width/2, [v['Regression R2'] for v in ablation_results.values()], width, label='Regression R² (GBR)', color='#3b82f6')
    ax.bar(x_pos + width/2, [v['Classification Macro F1'] for v in ablation_results.values()], width, label='Classification Macro F1 (RF)', color='#f59e0b')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(list(ablation_results.keys()), rotation=15, ha='right', fontsize=9)
    ax.set_ylabel('Score')
    ax.set_ylim(0.75, 1.0)
    ax.set_title('Ablation Study (Testing Feature Subsets)', fontsize=12, fontweight='bold')
    ax.legend(loc='lower left')
    plt.tight_layout()
    save_fig(fig, 'fig9_ablation_study.png')

    print("\nAll experiments finished and figures routed successfully!")


if __name__ == '__main__':
    main()
