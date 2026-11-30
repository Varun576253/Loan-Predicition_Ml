"""
models.py - the models we benchmark and the helpers to evaluate them.

Every model is wrapped in ONE sklearn Pipeline:

    preprocessor (impute + scale + one-hot)  ->  [optional PCA]  ->  classifier

so that the exact same object can be saved with joblib and re-used in the UI.
"""

import os
import pickle
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import (AdaBoostClassifier, GradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             brier_score_loss, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve,
                             precision_recall_curve)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from prep import RANDOM_STATE, build_preprocessor

SEED = RANDOM_STATE


def slug(name):
    """'PCA + Random Forest' -> 'PCA_plus_Random_Forest' (used for file names)."""
    return name.replace(" + ", "_plus_").replace(" ", "_")


def load_model(name):
    import joblib
    from prep import MODEL_DIR
    return joblib.load(MODEL_DIR / f"{slug(name)}.joblib")


def make_classifiers(pos_weight):
    """
    Returns {name: (classifier, use_pca)}.

    pos_weight = (#good loans / #bad loans) ~ 4. It tells the model that a
    missed defaulter matters more, because defaulters are the minority class.
    """
    pos_weight = float(pos_weight)   # plain float (CatBoost cannot be cloned with numpy types)
    return {
        # --- baseline -------------------------------------------------------
        "Logistic Regression": (LogisticRegression(
            max_iter=2000, class_weight="balanced"), False),

        # --- single tree ----------------------------------------------------
        "Decision Tree": (DecisionTreeClassifier(
            max_depth=8, min_samples_leaf=100, class_weight="balanced",
            random_state=SEED), False),

        # --- bagging ensemble ----------------------------------------------
        "Random Forest": (RandomForestClassifier(
            n_estimators=200, max_depth=16, min_samples_leaf=20,
            max_features="sqrt", class_weight="balanced_subsample",
            n_jobs=-1, random_state=SEED), False),

        # --- PCA (dimensionality reduction) + classifier --------------------
        "PCA + Logistic Regression": (LogisticRegression(
            max_iter=2000, class_weight="balanced"), True),
        "PCA + Random Forest": (RandomForestClassifier(
            n_estimators=200, max_depth=16, min_samples_leaf=20,
            class_weight="balanced_subsample", n_jobs=-1,
            random_state=SEED), True),

        # --- boosting family ------------------------------------------------
        "AdaBoost": (AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=2),
            n_estimators=200, learning_rate=0.5, random_state=SEED), False),
        "Gradient Boosting": (GradientBoostingClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.1, subsample=0.8,
            random_state=SEED), False),
        "XGBoost": (XGBClassifier(
            n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=pos_weight,
            tree_method="hist", eval_metric="auc", n_jobs=-1,
            random_state=SEED), False),
        "LightGBM": (LGBMClassifier(
            n_estimators=400, num_leaves=31, learning_rate=0.05, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.8, scale_pos_weight=pos_weight,
            n_jobs=-1, verbose=-1, random_state=SEED), False),
        "CatBoost": (CatBoostClassifier(
            iterations=400, depth=6, learning_rate=0.08,
            scale_pos_weight=pos_weight, verbose=0, thread_count=-1,
            random_seed=SEED), False),
    }


def make_pipeline(clf, X_train, use_pca=False, pca_variance=0.95,
                  add_indicator=True):
    """Preprocessor -> (PCA keeping 95% of the variance) -> classifier.
    pca_variance can also be an integer = exact number of components."""
    steps = [("prep", build_preprocessor(X_train, add_indicator=add_indicator))]
    if use_pca:
        steps.append(("pca", PCA(n_components=pca_variance, random_state=SEED)))
    steps.append(("model", clf))
    return Pipeline(steps)


# ============================================================================
# Evaluation helpers
# ============================================================================
def best_f1_threshold(y_true, proba):
    """Threshold that maximises F1 (chosen on the VALIDATION set)."""
    p, r, t = precision_recall_curve(y_true, proba)
    f1 = 2 * p * r / (p + r + 1e-12)
    return float(t[np.argmax(f1[:-1])])


def ks_statistic(y_true, proba):
    """Kolmogorov-Smirnov: max distance between the TPR and FPR curves.
    Very common in credit scoring (higher = better separation)."""
    fpr, tpr, _ = roc_curve(y_true, proba)
    return float(np.max(tpr - fpr))


def evaluate(y_true, proba, threshold):
    """All the metrics we report, in one dictionary."""
    pred = (proba >= threshold).astype(int)
    return {
        "ROC-AUC": roc_auc_score(y_true, proba),
        "PR-AUC": average_precision_score(y_true, proba),
        "KS": ks_statistic(y_true, proba),
        "Brier": brier_score_loss(y_true, proba),
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred),
        "F1": f1_score(y_true, pred),
        "Threshold": threshold,
    }


def model_size_mb(model):
    """Size of the model when serialised (pickled) in megabytes."""
    return len(pickle.dumps(model)) / 1e6


def fit_and_time(pipe, X_train, y_train):
    t0 = time.perf_counter()
    pipe.fit(X_train, y_train)
    return time.perf_counter() - t0


def predict_and_time(pipe, X):
    t0 = time.perf_counter()
    proba = pipe.predict_proba(X)[:, 1]
    return proba, time.perf_counter() - t0


def quick_fit_eval(pipe, X_tr, y_tr, X_te, y_te):
    """Fit and return only ROC-AUC (used in ablation / robustness loops)."""
    pipe.fit(X_tr, y_tr)
    return roc_auc_score(y_te, pipe.predict_proba(X_te)[:, 1])


# ============================================================================
# Cost-sensitive lending
# ============================================================================
def expected_cost(y_true, proba, threshold, cost_fn=10, cost_fp=1):
    """
    Approve if P(default) < threshold, decline otherwise.
      False negative (approve a defaulter)      -> cost_fn  (e.g. 10)
      False positive (decline a good borrower)  -> cost_fp  (e.g. 1)
    Returns average cost per applicant.
    """
    decline = proba >= threshold
    fn = np.sum((~decline) & (y_true == 1))
    fp = np.sum(decline & (y_true == 0))
    return (cost_fn * fn + cost_fp * fp) / len(y_true)


def cost_curve(y_true, proba, cost_ratio, thresholds=np.linspace(0.01, 0.99, 99)):
    y_true = np.asarray(y_true)
    costs = [expected_cost(y_true, proba, t, cost_ratio, 1) for t in thresholds]
    return pd.DataFrame({"threshold": thresholds, "cost": costs})
