"""
run_experiments.py
==================
Clean, student-level Machine Learning pipeline applying 5 core algorithms
practiced in laboratory sessions P1 through P10 plus Good Practices guidelines.

5 Core Algorithms:
1. Regularized Linear & Polynomial Regression [P1, P2, P4] (LinearRegression, PolynomialFeatures, Ridge)
2. Logistic Regression [P3, P4] (LogisticRegression with L2 penalty)
3. Support Vector Machine [P8] (SVC with Linear & RBF kernels)
4. Decision Tree [P9] (DecisionTreeClassifier & DecisionTreeRegressor with depth pruning)
5. Random Forest [P10] (RandomForestClassifier + feature importances & ablation)

Good Practices Applied:
- Fixed RANDOM_SEED = 42, early 80/20 stratified split, StandardScaler fit on Train only.
- DummyRegressor & DummyClassifier sanity baselines.
- Hyperparameters tuned via 5-fold GridSearchCV on Train only (Test kept untouched until final evaluation).
- MAE reported alongside R2 because extreme-usage outliers are retained.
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
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    mean_absolute_error, r2_score,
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
    - fig1 to fig5: Milestone 1 (Explore) -> followup_1_dec4 + final_project
    - fig6 to fig10: Milestone 2 (Model & iNterpret) -> followup_2_dec11 + final_project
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


def main():
    print("=============================================================")
    print("ML Project: Short-Form Media & Cognitive Performance")
    print("5 Core Practical Algorithms (P1 - P10) + Good Practices")
    print("=============================================================\n")

    # 1. Load Data
    df = pd.read_csv('data/kaggle_data.csv')
    print(f"[1] Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")

    # 2. Scrub & Feature Engineering (P1 & P2)
    print("    Missing values found:", int(df.isnull().sum().sum()))
    print("    Duplicate participant IDs:", int(df.duplicated(subset=['participant_id']).sum()))

    df_clean = df.copy()
    df_clean['daily_estimated_swipes'] = df_clean['swipes_per_minute'] * (df_clean['daily_short_form_hours'] * 60.0)
    df_clean['bedtime_scroll_hours'] = df_clean['bedtime_scroll_min'] / 60.0
    df_clean['short_form_ratio'] = df_clean['daily_short_form_hours'] / (df_clean['total_screen_time_hours'] + 1e-5)

    # Ensure output directories exist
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

    # Clear stale models and stale figures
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

    # 3. Feature Selection & Early Stratified Split (Good Practices)
    # 20 clean input features: bedtime_scroll_min replaced by bedtime_scroll_hours;
    # participant_id, sustained_attention_span_sec (leakage), and targets excluded from X.
    feature_cols = [
        'age', 'daily_short_form_hours', 'avg_clip_duration_sec',
        'swipes_per_minute', 'scroll_sessions_day',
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

    X_train_raw, X_test_raw, y_reg_train, y_reg_test, y_clf_train, y_clf_test = train_test_split(
        X, y_reg, y_clf, test_size=0.2, random_state=RANDOM_SEED, stratify=y_clf
    )

    # StandardScaler fit on Train only
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)
    print(f"\n[3] Stratified Split: Train = {X_train.shape[0]}, Test = {X_test.shape[0]}, Features = {len(all_features)}")

    # =============================================================
    # REGRESSION MODELS (Target: attention_retention_pct %)
    # =============================================================
    print("\n--- Regression Models (Target: attention_retention_pct %) ---")
    reg_results = {}

    # 0. Dummy Baseline
    dummy_reg = DummyRegressor(strategy='mean').fit(X_train, y_reg_train)
    dummy_r_pred = dummy_reg.predict(X_test)
    reg_results['Dummy Baseline (Mean)'] = {
        'Test R2': round(float(r2_score(y_reg_test, dummy_r_pred)), 4),
        'Test MAE (%)': round(float(mean_absolute_error(y_reg_test, dummy_r_pred)), 2)
    }

    # 1a. Linear Regression OLS [P1/P2]
    lr = LinearRegression().fit(X_train, y_reg_train)
    lr_pred = lr.predict(X_test)
    reg_results['Linear Regression (OLS) [P1/P2]'] = {
        'Test R2': round(float(r2_score(y_reg_test, lr_pred)), 4),
        'Test MAE (%)': round(float(mean_absolute_error(y_reg_test, lr_pred)), 2)
    }

    # 1b. Ridge Regression (L2) tuned via 5-fold CV on Train [P4]
    ridge_cv = GridSearchCV(
        Ridge(), {'alpha': [0.1, 1.0, 10.0, 50.0, 100.0]},
        cv=5, scoring='neg_mean_absolute_error'
    ).fit(X_train, y_reg_train)
    best_ridge = ridge_cv.best_estimator_
    ridge_pred = best_ridge.predict(X_test)
    reg_results[f"Ridge Linear (alpha={ridge_cv.best_params_['alpha']}) [P4]"] = {
        'Test R2': round(float(r2_score(y_reg_test, ridge_pred)), 4),
        'Test MAE (%)': round(float(mean_absolute_error(y_reg_test, ridge_pred)), 2)
    }

    # 1c. Polynomial Regression (deg 2) [P2]
    poly = PolynomialFeatures(degree=2, include_bias=False)
    X_train_poly = poly.fit_transform(X_train)
    X_test_poly = poly.transform(X_test)

    poly_ols = LinearRegression().fit(X_train_poly, y_reg_train)
    poly_ols_pred = poly_ols.predict(X_test_poly)
    reg_results['Polynomial Regression (deg 2) [P2]'] = {
        'Test R2': round(float(r2_score(y_reg_test, poly_ols_pred)), 4),
        'Test MAE (%)': round(float(mean_absolute_error(y_reg_test, poly_ols_pred)), 2)
    }

    # 1d. Regularized Polynomial (deg 2 + Ridge L2) tuned via 5-fold CV on Train [P2/P4]
    poly_ridge_cv = GridSearchCV(
        Ridge(), {'alpha': [1.0, 10.0, 50.0, 100.0, 500.0]},
        cv=5, scoring='neg_mean_absolute_error'
    ).fit(X_train_poly, y_reg_train)
    best_poly_ridge = poly_ridge_cv.best_estimator_
    poly_ridge_pred = best_poly_ridge.predict(X_test_poly)
    reg_results[f"Poly deg 2 + Ridge (alpha={poly_ridge_cv.best_params_['alpha']}) [P2/P4]"] = {
        'Test R2': round(float(r2_score(y_reg_test, poly_ridge_pred)), 4),
        'Test MAE (%)': round(float(mean_absolute_error(y_reg_test, poly_ridge_pred)), 2)
    }

    # 4a. Decision Tree Regressor (depth tuned via 5-fold CV on Train) [P9]
    dt_reg_cv = GridSearchCV(
        DecisionTreeRegressor(random_state=RANDOM_SEED),
        {'max_depth': [3, 5, 7, 9], 'min_samples_leaf': [10, 20]},
        cv=5, scoring='neg_mean_absolute_error'
    ).fit(X_train, y_reg_train)
    best_dt_reg = dt_reg_cv.best_estimator_
    dt_reg_pred = best_dt_reg.predict(X_test)
    reg_results[f"Decision Tree Reg (depth={dt_reg_cv.best_params_['max_depth']}) [P9]"] = {
        'Test R2': round(float(r2_score(y_reg_test, dt_reg_pred)), 4),
        'Test MAE (%)': round(float(mean_absolute_error(y_reg_test, dt_reg_pred)), 2)
    }

    for k, v in reg_results.items():
        print(f"  {k:<44} -> Test R2: {v['Test R2']:.4f} | MAE: {v['Test MAE (%)']:.2f}%")

    # =============================================================
    # CLASSIFICATION MODELS (Target: cognitive_decay_tier)
    # =============================================================
    print("\n--- Classification Models (Target: cognitive_decay_tier) ---")
    clf_results = {}

    # 0. Dummy Baseline
    dummy_clf = DummyClassifier(strategy='most_frequent').fit(X_train, y_clf_train)
    dummy_c_pred = dummy_clf.predict(X_test)
    clf_results['Dummy Baseline (Most Freq)'] = {
        'Accuracy': round(float(accuracy_score(y_clf_test, dummy_c_pred)), 4),
        'Macro F1': round(float(f1_score(y_clf_test, dummy_c_pred, average='macro')), 4)
    }

    # 2. Logistic Regression (L2 regularized, C tuned via 5-fold CV on Train) [P3/P4]
    lr_clf_cv = GridSearchCV(
        LogisticRegression(penalty='l2', max_iter=2000, random_state=RANDOM_SEED),
        {'C': [0.1, 1.0, 10.0]},
        cv=5, scoring='f1_macro'
    ).fit(X_train, y_clf_train)
    log_reg = lr_clf_cv.best_estimator_
    log_pred = log_reg.predict(X_test)
    clf_results[f"Logistic Regression (C={lr_clf_cv.best_params_['C']}) [P3/P4]"] = {
        'Accuracy': round(float(accuracy_score(y_clf_test, log_pred)), 4),
        'Macro F1': round(float(f1_score(y_clf_test, log_pred, average='macro')), 4)
    }

    # 3a. Support Vector Machine - Linear Kernel [P8]
    svc_lin_cv = GridSearchCV(
        SVC(kernel='linear', random_state=RANDOM_SEED),
        {'C': [0.5, 1.0, 5.0]},
        cv=3, scoring='f1_macro'
    ).fit(X_train, y_clf_train)
    svc_lin = svc_lin_cv.best_estimator_
    svc_lin_pred = svc_lin.predict(X_test)
    clf_results[f"SVM Linear (C={svc_lin_cv.best_params_['C']}) [P8]"] = {
        'Accuracy': round(float(accuracy_score(y_clf_test, svc_lin_pred)), 4),
        'Macro F1': round(float(f1_score(y_clf_test, svc_lin_pred, average='macro')), 4)
    }

    # 3b. Support Vector Machine - RBF Kernel [P8]
    svc_rbf_cv = GridSearchCV(
        SVC(kernel='rbf', random_state=RANDOM_SEED),
        {'C': [1.0, 5.0, 10.0]},
        cv=3, scoring='f1_macro'
    ).fit(X_train, y_clf_train)
    svc_rbf = svc_rbf_cv.best_estimator_
    svc_rbf_pred = svc_rbf.predict(X_test)
    clf_results[f"SVM RBF (C={svc_rbf_cv.best_params_['C']}) [P8]"] = {
        'Accuracy': round(float(accuracy_score(y_clf_test, svc_rbf_pred)), 4),
        'Macro F1': round(float(f1_score(y_clf_test, svc_rbf_pred, average='macro')), 4)
    }

    # 4b. Decision Tree Classifier (Entropy + max_depth tuned via 5-fold CV on Train) [P9]
    tree_cv = GridSearchCV(
        DecisionTreeClassifier(criterion='entropy', random_state=RANDOM_SEED),
        {'max_depth': [3, 5, 7], 'min_samples_leaf': [10, 20]},
        cv=5, scoring='f1_macro'
    ).fit(X_train, y_clf_train)
    tree_clf = tree_cv.best_estimator_
    tree_pred = tree_clf.predict(X_test)
    clf_results[f"Decision Tree (depth={tree_cv.best_params_['max_depth']}) [P9]"] = {
        'Accuracy': round(float(accuracy_score(y_clf_test, tree_pred)), 4),
        'Macro F1': round(float(f1_score(y_clf_test, tree_pred, average='macro')), 4)
    }

    # 5. Random Forest Classifier [P10]
    rf_clf = RandomForestClassifier(
        n_estimators=100, criterion='entropy', max_depth=10, min_samples_leaf=5,
        random_state=RANDOM_SEED
    ).fit(X_train, y_clf_train)
    rf_pred = rf_clf.predict(X_test)
    clf_results['Random Forest Classifier [P10]'] = {
        'Accuracy': round(float(accuracy_score(y_clf_test, rf_pred)), 4),
        'Macro F1': round(float(f1_score(y_clf_test, rf_pred, average='macro')), 4)
    }

    for k, v in clf_results.items():
        print(f"  {k:<44} -> Accuracy: {v['Accuracy']*100:.2f}% | Macro F1: {v['Macro F1']:.4f}")

    # Confusion matrices
    clf_confusion_matrices = {
        'Logistic Regression [P3/P4]': confusion_matrix(y_clf_test, log_pred, labels=tier_order).tolist(),
        'Decision Tree [P9]': confusion_matrix(y_clf_test, tree_pred, labels=tier_order).tolist(),
        'Random Forest Classifier [P10]': confusion_matrix(y_clf_test, rf_pred, labels=tier_order).tolist()
    }

    # Feature importances from Random Forest [P10]
    rf_feat_imp = sorted(zip(all_features, rf_clf.feature_importances_), key=lambda x: x[1], reverse=True)

    # =============================================================
    # ABLATION STUDIES (Evaluating Causal Habits vs Fatigue Metrics)
    # Using Poly+Ridge (Reg) and Random Forest (Clf) from our 5 algorithms
    # =============================================================
    print("\n--- Ablation Studies (Full 20 vs. Causal Habits Only vs. Subsets) ---")
    fatigue_names = {'working_memory_score', 'task_switch_latency_sec', 'brain_fog_score', 'dopamine_burnout_index'}
    causal_habits_indices = [i for i, f in enumerate(all_features) if f not in fatigue_names]
    fatigue_only_indices = [i for i, f in enumerate(all_features) if f in fatigue_names]
    no_bedtime_indices = [i for i, f in enumerate(all_features) if f != 'bedtime_scroll_hours']
    no_swipes_indices = [i for i, f in enumerate(all_features) if f not in {'swipes_per_minute', 'daily_estimated_swipes'}]

    ablation_experiments = {
        'Full Model (20 features)': list(range(len(all_features))),
        'Causal Habits Only (16)': causal_habits_indices,
        'Fatigue Metrics Only (4)': fatigue_only_indices,
        'Without Bedtime Scroll': no_bedtime_indices,
        'Without Swipe Velocity': no_swipes_indices
    }

    ablation_results = {}
    for name, indices in ablation_experiments.items():
        poly_sub = PolynomialFeatures(degree=2, include_bias=False)
        X_tr_sub_p = poly_sub.fit_transform(X_train[:, indices])
        X_te_sub_p = poly_sub.transform(X_test[:, indices])
        reg_sub = Ridge(alpha=poly_ridge_cv.best_params_['alpha']).fit(X_tr_sub_p, y_reg_train)
        sub_r2 = r2_score(y_reg_test, reg_sub.predict(X_te_sub_p))

        clf_sub = RandomForestClassifier(n_estimators=100, criterion='entropy', max_depth=10, min_samples_leaf=5, random_state=RANDOM_SEED)
        clf_sub.fit(X_train[:, indices], y_clf_train)
        sub_f1 = f1_score(y_clf_test, clf_sub.predict(X_test[:, indices]), average='macro')

        ablation_results[name] = {
            'Regression R2': round(float(sub_r2), 4),
            'Classification Macro F1': round(float(sub_f1), 4)
        }
        print(f"  {name:<30} -> Reg R2 (Poly+Ridge): {sub_r2:.4f} | Clf Macro F1 (RF): {sub_f1:.4f}")

    # =============================================================
    # SAVE MODELS & METRICS
    # =============================================================
    joblib.dump(lr, 'final_project/models/reg_linear_regression.joblib')
    joblib.dump(best_poly_ridge, 'final_project/models/reg_poly_ridge.joblib')
    joblib.dump(best_dt_reg, 'final_project/models/reg_decision_tree.joblib')
    joblib.dump(log_reg, 'final_project/models/clf_logistic_regression.joblib')
    joblib.dump(svc_rbf, 'final_project/models/clf_svc_rbf.joblib')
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
    # GENERATE CLEAN FIGURES
    # =============================================================
    print("\n--- Generating Clean Figures for Deliverables ---")

    # FIG 1: Distributions (clean histograms without KDE)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.histplot(df['attention_retention_pct'], color='#2563eb', bins=30, edgecolor='white', ax=axes[0])
    axes[0].set_title('Distribution of Attention Retention (%)', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Attention Retention (%)')
    axes[0].axvline(df['attention_retention_pct'].mean(), color='red', linestyle='--', label=f'Mean: {df["attention_retention_pct"].mean():.1f}%')
    axes[0].legend()

    sns.histplot(df['daily_short_form_hours'], color='#7c3aed', bins=30, edgecolor='white', ax=axes[1])
    axes[1].set_title('Distribution of Daily Short-Form Usage (hours)', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Daily Hours')
    axes[1].axvline(df['daily_short_form_hours'].mean(), color='red', linestyle='--', label=f'Mean: {df["daily_short_form_hours"].mean():.1f}h')
    axes[1].legend()
    plt.tight_layout()
    save_fig(fig, 'fig1_distributions.png')

    # FIG 2: Boxplots by Tier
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

    # FIG 3: Platform Comparison (Hours vs Swipe Velocity vs Attention Retention)
    platform_order = ['YouTube Shorts', 'Instagram Reels', 'TikTok', 'Snapchat Spotlight']
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    sns.barplot(data=df, x='primary_platform', y='daily_short_form_hours', order=platform_order, hue='primary_platform', hue_order=platform_order, palette='Blues_d', legend=False, ax=axes[0])
    axes[0].set_title('Avg. Daily Hours (~3.2h across all apps)', fontsize=11, fontweight='bold')
    axes[0].set_xlabel('')
    axes[0].set_ylabel('Daily Hours')
    axes[0].tick_params(axis='x', rotation=15)

    sns.barplot(data=df, x='primary_platform', y='swipes_per_minute', order=platform_order, hue='primary_platform', hue_order=platform_order, palette='Oranges_d', legend=False, ax=axes[1])
    axes[1].set_title('Avg. Swipes/Min (4.1 -> 9.2)', fontsize=11, fontweight='bold')
    axes[1].set_xlabel('')
    axes[1].set_ylabel('Swipes per Minute')
    axes[1].tick_params(axis='x', rotation=15)

    sns.barplot(data=df, x='primary_platform', y='attention_retention_pct', order=platform_order, hue='primary_platform', hue_order=platform_order, palette='Purples_d', legend=False, ax=axes[2])
    axes[2].set_title('Avg. Attention Retention (64.2% -> 49.2%)', fontsize=11, fontweight='bold')
    axes[2].set_xlabel('')
    axes[2].set_ylabel('Attention Retention (%)')
    axes[2].tick_params(axis='x', rotation=15)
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
    plt.title('Correlation Matrix (Habits & Fatigue vs. Attention Retention)', fontsize=13, fontweight='bold', pad=10)
    plt.tight_layout()
    save_fig(plt.gcf(), 'fig4_correlation_matrix.png')

    # FIG 5: Scatter & Polynomial Curve Fit (P1 vs P2)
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
    ax.set_title('Attention Retention (%) vs Daily Hours (Polynomial Fit - P2)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Daily Short-Form Hours')
    ax.set_ylabel('Attention Retention (%)')
    ax.legend(loc='upper right')
    plt.tight_layout()
    save_fig(fig, 'fig5_attention_decay_curve.png')

    # FIG 6: Model Benchmarks (5 core algorithms)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    reg_plot_keys = [k for k in reg_results.keys() if not k.startswith('Dummy')]
    r2_vals = [reg_results[k]['Test R2'] for k in reg_plot_keys]
    axes[0].barh(reg_plot_keys, r2_vals, color='#3b82f6')
    axes[0].set_xlabel('Test R² Score')
    axes[0].set_xlim(0.80, 1.0)
    axes[0].set_title('Regression Benchmark (P1, P2, P4, P9)', fontsize=11, fontweight='bold')
    for i, v in enumerate(r2_vals):
        axes[0].text(v + 0.003, i, f'{v:.4f}', va='center', fontsize=8.5, fontweight='bold')

    clf_plot_keys = [k for k in clf_results.keys() if not k.startswith('Dummy')]
    f1_vals = [clf_results[k]['Macro F1'] for k in clf_plot_keys]
    axes[1].barh(clf_plot_keys, f1_vals, color='#10b981')
    axes[1].set_xlabel('Test Macro F1-Score')
    axes[1].set_xlim(0.75, 1.0)
    axes[1].set_title('Classification Benchmark (P3/P4, P8, P9, P10)', fontsize=11, fontweight='bold')
    for i, v in enumerate(f1_vals):
        axes[1].text(v + 0.004, i, f'{v:.4f}', va='center', fontsize=8.5, fontweight='bold')
    plt.tight_layout()
    save_fig(fig, 'fig6_model_benchmarks.png')

    # FIG 7: Confusion Matrix of Random Forest (P10)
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
    ax.set_title('Top Feature Importances (Random Forest - P10)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Importance Score')
    for i, v in enumerate(feat_vals):
        ax.text(v + 0.008, i, f'{v*100:.1f}%', va='center', fontsize=9)
    plt.tight_layout()
    save_fig(fig, 'fig8_feature_importance.png')

    # FIG 9: Ablation Study
    fig, ax = plt.subplots(figsize=(10, 5))
    x_pos = np.arange(len(ablation_results))
    width = 0.35
    ax.bar(x_pos - width/2, [v['Regression R2'] for v in ablation_results.values()], width, label='Regression R² (Poly+Ridge)', color='#3b82f6')
    ax.bar(x_pos + width/2, [v['Classification Macro F1'] for v in ablation_results.values()], width, label='Classification Macro F1 (RF)', color='#f59e0b')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(list(ablation_results.keys()), rotation=15, ha='right', fontsize=9)
    ax.set_ylabel('Score')
    ax.set_ylim(0.70, 1.0)
    ax.set_title('Ablation Study: Causal Habits vs. Neuro-Fatigue Metrics', fontsize=12, fontweight='bold')
    ax.legend(loc='lower left')
    plt.tight_layout()
    save_fig(fig, 'fig9_ablation_study.png')

    # FIG 10: Decision Tree Rules Snapshot (P9 - top 3 levels for readability)
    fig, ax = plt.subplots(figsize=(16, 7))
    plot_tree(
        tree_clf, max_depth=3, feature_names=all_features,
        class_names=short_labels, filled=True, rounded=True, fontsize=8, ax=ax
    )
    ax.set_title('Pruned Decision Tree Rules Snapshot (P9, top 3 levels shown)', fontsize=13, fontweight='bold')
    plt.tight_layout()
    save_fig(fig, 'fig10_decision_tree.png')

    print("\nAll 5 core algorithms finished and figures routed successfully!")


if __name__ == '__main__':
    main()
