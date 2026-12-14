"""
run_experiments.py
==================
Reproducible end-to-end Machine Learning pipeline for:
"Short-Form Media Habits & Cognitive Performance"

Selected Classification Models (Target: cognitive_decay_tier, 4 ordinal tiers):
- Sanity Baseline: DummyClassifier(strategy='most_frequent')
1. Logistic Regression (L2-regularized multi-class classifier)
2. Support Vector Machine (SVC with RBF kernel)
3. Random Forest Classifier (100 trees, criterion='entropy')
4. Voting Classifier Ensemble (Hard Voting vs Soft Voting combining 1, 2, 3)

Followed by Interpretability (LogReg multicollinearity check + Random Forest Feature Importances)
and Systematic Ablation Studies (Causal Habits vs Neuro-Fatigue & Pacing Velocity).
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

from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix
)

RANDOM_SEED = 42

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans, Arial, Helvetica'
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8


def save_fig(fig, filename):
    """Saves figures to final_project/figures and presentation/assets."""
    for d in ['final_project/figures', 'final_project/presentation/assets']:
        os.makedirs(d, exist_ok=True)
        fig.savefig(os.path.join(d, filename), dpi=180)
    plt.close(fig)


def main():
    print("=============================================================")
    print("ML Project: Short-Form Media & Cognitive Performance")
    print("Classification + Voting Ensemble (Hard vs Soft) + Ablation")
    print("=============================================================\n")

    # 1. Load Raw Data
    df = pd.read_csv('data/kaggle_data.csv')
    print(f"[1] Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    print("    Missing values found:", int(df.isnull().sum().sum()))
    print("    Duplicate participant IDs:", int(df.duplicated(subset=['participant_id']).sum()))

    # 2. Scrub & Feature Engineering (19 raw -> 20 X + 2 Y)
    df_clean = df.copy()
    df_clean['daily_estimated_swipes'] = df_clean['swipes_per_minute'] * (df_clean['daily_short_form_hours'] * 60.0)
    df_clean['bedtime_scroll_hours'] = df_clean['bedtime_scroll_min'] / 60.0
    df_clean['short_form_ratio'] = df_clean['daily_short_form_hours'] / (df_clean['total_screen_time_hours'] + 1e-5)

    feature_cols = [
        'age', 'daily_short_form_hours', 'avg_clip_duration_sec',
        'swipes_per_minute', 'scroll_sessions_day',
        'total_sleep_hours', 'multitasking_score', 'total_screen_time_hours',
        'working_memory_score', 'task_switch_latency_sec', 'brain_fog_score',
        'dopamine_burnout_index', 'daily_estimated_swipes',
        'bedtime_scroll_hours', 'short_form_ratio'
    ]
    df_encoded = pd.get_dummies(df_clean, columns=['primary_platform', 'gender'], drop_first=True, dtype=int)
    all_features = feature_cols + [c for c in df_encoded.columns if c.startswith('primary_platform_') or c.startswith('gender_')]

    os.makedirs('data', exist_ok=True)
    os.makedirs('final_project/models', exist_ok=True)

    # Clear stale models and obsolete figures
    for old_m in glob.glob('final_project/models/*.joblib'):
        os.remove(old_m)
    for stale_fig in ['fig5_attention_decay_curve.png', 'fig10_decision_tree.png', 'fig9_ablation_study.png']:
        for folder in ['final_project/figures', 'final_project/presentation/assets']:
            p = os.path.join(folder, stale_fig)
            if os.path.exists(p):
                os.remove(p)

    df_prepared = df_encoded[all_features + ['attention_retention_pct', 'cognitive_decay_tier']]
    df_prepared.to_csv('data/cleaned_engineered_data.csv', index=False)
    print(f"    Saved prepared matrix ({df_prepared.shape[0]} x {df_prepared.shape[1]}) to data/cleaned_engineered_data.csv")

    tier_order = [
        'Normal / Intact Focus',
        'Mild Attentional Strain',
        'Severe Focus Fragmentation',
        'Acute Brain Rot / Executive Burnout'
    ]
    short_tiers = ['Normal', 'Mild', 'Severe', 'Acute']
    tier_counts = df['cognitive_decay_tier'].value_counts().reindex(tier_order).to_dict()
    print("    Class distribution:", tier_counts)

    # 3. Stratified Split & StandardScaler fit on Train only
    X = df_prepared[all_features].values
    y_clf = df_prepared['cognitive_decay_tier'].values

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y_clf, test_size=0.2, random_state=RANDOM_SEED, stratify=y_clf
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)
    print(f"\n[2] Stratified Split: Train = {X_train.shape[0]}, Test = {X_test.shape[0]}, Features = {len(all_features)}")

    # =============================================================
    # BASE MODELS + METAPARAMETER TUNING ON TRAIN ONLY
    # =============================================================
    print("\n--- Tuning Base Classifiers (CV scoring='f1_macro' on Train) ---")
    clf_results = {}

    # 0. Dummy Sanity Floor (one-time Accuracy Paradox demonstration)
    dummy_clf = DummyClassifier(strategy='most_frequent').fit(X_train, y_train)
    dummy_pred = dummy_clf.predict(X_test)
    dummy_acc = round(float(accuracy_score(y_test, dummy_pred)), 4)
    dummy_f1 = round(float(f1_score(y_test, dummy_pred, average='macro')), 4)
    print(f"  [Accuracy Paradox Check] Dummy (most_frequent): {dummy_acc*100:.2f}% Accuracy vs {dummy_f1:.4f} Macro F1 -> Discarding Accuracy.")
    clf_results['Dummy Baseline (Most Freq)'] = {
        'Macro F1': dummy_f1,
        'Acute Recall': 0.0
    }

    # 1. Logistic Regression (L2)
    c_grid_lr = [0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]
    lr_cv = GridSearchCV(
        LogisticRegression(penalty='l2', max_iter=2000, random_state=RANDOM_SEED),
        {'C': c_grid_lr}, cv=5, scoring='f1_macro', return_train_score=True
    ).fit(X_train, y_train)
    best_lr = lr_cv.best_estimator_
    lr_pred = best_lr.predict(X_test)

    # 2. Support Vector Machine (RBF) — tune fast without probability=True, then enable probability=True only for Soft Voting
    svc_rbf_cv = GridSearchCV(
        SVC(kernel='rbf', random_state=RANDOM_SEED),
        {'C': [0.5, 1.0, 5.0, 10.0], 'gamma': ['scale', 0.01, 0.05, 0.1]},
        cv=3, scoring='f1_macro'
    ).fit(X_train, y_train)
    best_svc_rbf = svc_rbf_cv.best_estimator_
    svc_pred = best_svc_rbf.predict(X_test)

    # 3. Random Forest Classifier (100 trees, entropy)
    rf_cv = GridSearchCV(
        RandomForestClassifier(n_estimators=100, criterion='entropy', random_state=RANDOM_SEED),
        {'max_depth': [6, 10, 14, None], 'min_samples_leaf': [1, 3, 5]},
        cv=3, scoring='f1_macro'
    ).fit(X_train, y_train)
    best_rf = rf_cv.best_estimator_
    rf_pred = best_rf.predict(X_test)

    # 4. Voting Classifier Ensemble (Hard vs Soft)
    svc_prob_params = {**best_svc_rbf.get_params(), 'probability': True}
    voting_hard = VotingClassifier(
        estimators=[
            ('lr', LogisticRegression(**best_lr.get_params())),
            ('svc', SVC(**best_svc_rbf.get_params())),
            ('rf', RandomForestClassifier(**best_rf.get_params()))
        ],
        voting='hard'
    ).fit(X_train, y_train)
    vhard_pred = voting_hard.predict(X_test)

    voting_soft = VotingClassifier(
        estimators=[
            ('lr', LogisticRegression(**best_lr.get_params())),
            ('svc', SVC(**svc_prob_params)),
            ('rf', RandomForestClassifier(**best_rf.get_params()))
        ],
        voting='soft'
    ).fit(X_train, y_train)
    vsoft_pred = voting_soft.predict(X_test)

    eval_map = [
        (f"Logistic Regression (C={lr_cv.best_params_['C']})", lr_pred),
        (f"SVM RBF (C={svc_rbf_cv.best_params_['C']}, gamma={svc_rbf_cv.best_params_['gamma']})", svc_pred),
        (f"Random Forest (depth={rf_cv.best_params_['max_depth']}, leaf={rf_cv.best_params_['min_samples_leaf']})", rf_pred),
        ("Voting Classifier (Hard)", vhard_pred),
        ("Voting Classifier (Soft)", vsoft_pred),
    ]

    tier_idx = {t: i for i, t in enumerate(tier_order)}
    acute_label = 'Acute Brain Rot / Executive Burnout'
    confusion_matrices = {}
    jump_errors = {}

    for label, preds in eval_map:
        rep = classification_report(y_test, preds, labels=tier_order, output_dict=True, zero_division=0)
        diffs = np.abs([tier_idx[yt] - tier_idx[yp] for yt, yp in zip(y_test, preds)])
        clf_results[label] = {
            'Macro F1': round(float(f1_score(y_test, preds, average='macro')), 4),
            'Acute Precision': round(float(rep[acute_label]['precision']), 4),
            'Acute Recall': round(float(rep[acute_label]['recall']), 4),
            'Acute F1': round(float(rep[acute_label]['f1-score']), 4)
        }
        confusion_matrices[label] = confusion_matrix(y_test, preds, labels=tier_order).tolist()
        jump_errors[label] = {
            'exact': int((diffs == 0).sum()),
            'off_by_1': int((diffs == 1).sum()),
            'off_by_2_plus': int((diffs >= 2).sum())
        }

    for k, v in clf_results.items():
        print(f"  {k:<45} -> Macro F1: {v['Macro F1']:.4f} | Acute Recall: {v['Acute Recall']*100:.1f}%")

    # Feature Importances from tuned Random Forest
    rf_feat_imp = sorted(zip(all_features, best_rf.feature_importances_), key=lambda x: x[1], reverse=True)

    # =============================================================
    # ABLATION STUDIES (Using Best Random Forest & Soft Voting)
    # =============================================================
    print("\n--- Ablation Studies (Feature Subsets) ---")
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
        rf_sub = RandomForestClassifier(**best_rf.get_params()).fit(X_train[:, indices], y_train)
        rf_sub_p = rf_sub.predict(X_test[:, indices])

        vs_sub = VotingClassifier(
            estimators=[
                ('lr', LogisticRegression(**best_lr.get_params())),
                ('svc', SVC(**svc_prob_params)),
                ('rf', RandomForestClassifier(**best_rf.get_params()))
            ],
            voting='soft'
        ).fit(X_train[:, indices], y_train)
        vs_sub_p = vs_sub.predict(X_test[:, indices])

        ablation_results[name] = {
            'RF Macro F1': round(float(f1_score(y_test, rf_sub_p, average='macro')), 4),
            'Soft Voting Macro F1': round(float(f1_score(y_test, vs_sub_p, average='macro')), 4)
        }
        print(f"  {name:<26} -> RF F1: {ablation_results[name]['RF Macro F1']:.4f} | Soft Voting F1: {ablation_results[name]['Soft Voting Macro F1']:.4f}")

    # =============================================================
    # SAVE MODELS & METRICS JSON
    # =============================================================
    joblib.dump(best_lr, 'final_project/models/clf_logistic_regression.joblib')
    joblib.dump(best_svc_rbf, 'final_project/models/clf_svc_rbf.joblib')
    joblib.dump(best_rf, 'final_project/models/clf_random_forest.joblib')
    joblib.dump(voting_hard, 'final_project/models/clf_voting_hard.joblib')
    joblib.dump(voting_soft, 'final_project/models/clf_voting_soft.joblib')

    summary_data = {
        'metadata': {
            'random_seed': RANDOM_SEED,
            'n_records': int(df.shape[0]),
            'n_features': int(len(all_features)),
            'train_size': int(X_train.shape[0]),
            'test_size': int(X_test.shape[0]),
            'classification_target': 'cognitive_decay_tier (4 ordinal tiers)'
        },
        'best_params': {
            'logistic_regression': lr_cv.best_params_,
            'svm_rbf': svc_rbf_cv.best_params_,
            'random_forest': rf_cv.best_params_
        },
        'classification_benchmarks': clf_results,
        'confusion_matrices': confusion_matrices,
        'ordinal_jump_errors': jump_errors,
        'ablation_study': ablation_results,
        'feature_importance_top7': [(k, round(float(v), 4)) for k, v in rf_feat_imp[:7]]
    }

    with open('final_project/models/pipeline_metrics.json', 'w') as f:
        json.dump(summary_data, f, indent=2)

    # =============================================================
    # GENERATE CLEAN FIGURES
    # =============================================================
    print("\n--- Generating Clean Figures ---")

    # FIG 1: Distributions (clean histograms, no KDE)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.histplot(df['attention_retention_pct'], color='#2563eb', bins=30, edgecolor='white', ax=axes[0])
    axes[0].set_title('Distribution of Attention Retention (%)', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Attention Retention (%)')
    axes[0].axvline(df['attention_retention_pct'].mean(), color='red', linestyle='--', label=f'Mean: {df["attention_retention_pct"].mean():.1f}%')
    axes[0].legend()

    tier_colors = ['#10b981', '#f59e0b', '#f97316', '#ef4444']
    sns.countplot(data=df, x='cognitive_decay_tier', hue='cognitive_decay_tier', order=tier_order, palette=tier_colors, legend=False, ax=axes[1])
    axes[1].set_title('Cognitive Decay Severity Tiers (Imbalanced Classes)', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('')
    axes[1].tick_params(axis='x', rotation=18)
    plt.tight_layout()
    save_fig(fig, 'fig1_distributions.png')

    # FIG 2: Boxplots by Tier
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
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

    # FIG 3: Platform Comparison (3 panels)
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

    # FIG 4: Correlation Matrix Heatmap (all 15 non-binary X features + retention)
    corr_cols = feature_cols + ['attention_retention_pct']
    fig, ax = plt.subplots(figsize=(13.5, 10.5))
    sns.heatmap(df_clean[corr_cols].corr(), annot=True, fmt='.2f', annot_kws={'size': 8}, cmap='coolwarm', vmin=-1, vmax=1, square=True, ax=ax)
    ax.set_title('Pearson Correlation Matrix (All 15 Non-Binary Features in X + Retention)', fontsize=13, fontweight='bold', pad=12)
    plt.tight_layout()
    save_fig(fig, 'fig4_correlation_matrix.png')

    # FIG 6: Classification Benchmark (Macro F1 Progression across All Models)
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    clf_keys = [k for k in clf_results if not k.startswith('Dummy')]
    f1_vals = [clf_results[k]['Macro F1'] for k in clf_keys]
    x_idx = np.arange(len(clf_keys))
    bar_colors = ['#6366f1', '#8b5cf6', '#f59e0b', '#3b82f6', '#10b981']
    bars = ax.bar(x_idx, f1_vals, width=0.52, color=bar_colors, edgecolor='white', linewidth=1.2)
    for b, val in zip(bars, f1_vals):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.003, f"{val:.4f}", ha='center', va='bottom', fontsize=10, fontweight='bold', color='#1e293b')
    ax.set_xticks(x_idx)
    ax.set_xticklabels([k.split(' (')[0] + (' Hard' if 'Hard' in k else (' Soft' if 'Soft' in k else '')) for k in clf_keys], rotation=12)
    ax.set_ylim(0.78, 0.96)
    ax.set_ylabel('Test Macro F1-Score', fontweight='bold')
    ax.set_title('Model Progression: Test Macro F1 vs. Dummy Floor (0.1502)', fontsize=12, fontweight='bold')
    plt.tight_layout()
    save_fig(fig, 'fig6_model_benchmarks.png')

    # FIG 7: Confusion Matrices (Random Forest vs Voting Hard vs Voting Soft)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    rf_key = [k for k in clf_results if k.startswith('Random Forest')][0]
    cm_specs = [(rf_key, 'Oranges'), ('Voting Classifier (Hard)', 'Blues'), ('Voting Classifier (Soft)', 'Greens')]
    for ax, (title, cmap) in zip(axes, cm_specs):
        sns.heatmap(confusion_matrices[title], annot=True, fmt='d', cmap=cmap, xticklabels=short_tiers, yticklabels=short_tiers, ax=ax)
        ax.set_title(title, fontsize=10.5, fontweight='bold')
        ax.set_xlabel('Predicted Tier')
        ax.set_ylabel('True Tier')
    plt.tight_layout()
    save_fig(fig, 'fig7_confusion_matrix.png')

    # FIG 8: Interpretability (LogReg C=100 vs C=0.1 vs Random Forest Importance)
    lr_strong = LogisticRegression(penalty='l2', C=0.1, max_iter=2000, random_state=RANDOM_SEED).fit(X_train, y_train)
    acute_idx_best = list(best_lr.classes_).index(acute_label)
    acute_idx_str = list(lr_strong.classes_).index(acute_label)
    w_weak = pd.Series(best_lr.coef_[acute_idx_best], index=all_features)
    w_str = pd.Series(lr_strong.coef_[acute_idx_str], index=all_features)
    rf_imp_s = pd.Series(best_rf.feature_importances_, index=all_features)

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.2))
    s1 = w_weak[w_weak.abs().sort_values(ascending=False).head(10).index].sort_values()
    axes[0].barh(s1.index, s1.values, color=['#10b981' if v < 0 else '#ef4444' for v in s1.values])
    axes[0].axvline(0, color='#334155', linewidth=0.9)
    axes[0].set_title('LogReg Acute Weights C=100 (Multicollinearity Flip)', fontsize=10, fontweight='bold')

    s2 = w_str[w_str.abs().sort_values(ascending=False).head(10).index].sort_values()
    axes[1].barh(s2.index, s2.values, color=['#10b981' if v < 0 else '#ef4444' for v in s2.values])
    axes[1].axvline(0, color='#334155', linewidth=0.9)
    axes[1].set_title('LogReg Acute Weights C=0.1 (Stabilized L2)', fontsize=10, fontweight='bold')

    s3 = rf_imp_s.sort_values(ascending=False).head(10).sort_values()
    axes[2].barh(s3.index, s3.values * 100, color='#4f46e5')
    axes[2].set_title('Random Forest Top 10 Feature Importances', fontsize=10, fontweight='bold')
    axes[2].set_xlabel('Relative Importance (%)')
    plt.tight_layout()
    save_fig(fig, 'fig8_feature_importance.png')

    # FIG 9: Ablation Study (RF Macro F1 vs Soft Voting Macro F1 across Subsets)
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    abl_labels = list(ablation_results.keys())[::-1]
    rf_f1_abl = [ablation_results[k]['RF Macro F1'] for k in abl_labels]
    vs_f1_abl = [ablation_results[k]['Soft Voting Macro F1'] for k in abl_labels]
    ax.barh(np.arange(len(abl_labels)) - 0.18, rf_f1_abl, height=0.35, color='#f59e0b', label='Random Forest Macro F1')
    ax.barh(np.arange(len(abl_labels)) + 0.18, vs_f1_abl, height=0.35, color='#10b981', label='Soft Voting Macro F1')
    ax.set_yticks(np.arange(len(abl_labels)))
    ax.set_yticklabels(abl_labels)
    ax.set_xlim(0.70, 0.96)
    ax.set_xlabel('Test Macro F1-Score')
    ax.set_title('Ablation Study: Causal Habits vs. Neuro-Fatigue & Swipe Velocity', fontsize=12, fontweight='bold', pad=28)
    ax.legend(bbox_to_anchor=(0.5, 1.01), loc='lower center', ncol=2, frameon=True)
    plt.tight_layout()
    save_fig(fig, 'fig9_ablation_study.png')

    print("\nAll classification + Voting + Ablation experiments and figures finished cleanly!")


if __name__ == '__main__':
    main()
