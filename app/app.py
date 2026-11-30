"""
Loan Default Risk Studio - Streamlit user interface.

Run from the project folder:
    streamlit run app/app.py

Tabs
----
1. Score an applicant   : form -> P(default) -> approve/decline -> explanation
2. What-if analysis     : change one input and watch the risk change (all models)
3. Model comparison     : benchmark table, ROC curves, efficiency, robustness
4. Policy simulator     : pick a cost ratio -> best threshold -> effect on the loan book
5. Batch scoring        : upload a CSV of applicants -> download decisions
6. Analysis gallery     : every figure produced by the notebooks
"""
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
import prep
import models

st.set_page_config(page_title="Loan Default Risk Studio", page_icon="🏦", layout="wide")


class PlattCalibrator:
    """Maps a raw model score to a calibrated probability with a logistic curve."""
    def fit(self, score, y):
        self.lr = LogisticRegression().fit(score.reshape(-1, 1), y)
        return self

    def predict(self, score):
        return self.lr.predict_proba(np.asarray(score).reshape(-1, 1))[:, 1]

GOOD, BAD, GREY = "#2a78d6", "#eb6834", "#b5b3ac"
MD = prep.MODEL_DIR


# ============================================================================
# Loading (cached so it happens only once)
# ============================================================================
@st.cache_resource
def load_everything():
    bench = pd.read_csv(MD / "benchmark_results.csv", index_col=0)
    pipes = {name: models.load_model(name) for name in bench.index}
    val = pd.read_csv(MD / "val_predictions.csv", index_col=0)
    test = pd.read_csv(MD / "test_predictions.csv", index_col=0)
    # one calibrator per model, fitted on the validation predictions.
    # Platt scaling (a logistic curve on the raw score) is smooth, so small input changes give small
    # probability changes - important for the explanation and what-if tabs. (Isotonic regression is
    # equally accurate - see notebook 05 - but is a step function.)
    calib = {n: PlattCalibrator().fit(val[n].values, val["y_true"].values) for n in bench.index}
    template = pd.read_json(MD / "template_row.json", typ="series")
    feature_cols = json.load(open(MD / "feature_columns.json"))
    d = joblib.load(prep.DATA_DIR / "splits.joblib")
    return bench, pipes, val, test, calib, template, feature_cols, d["X_test"], d["X_train"]


bench, PIPES, VAL, TEST, CALIB, TEMPLATE, FEATURES, X_TEST, X_TRAIN = load_everything()
MODEL_NAMES = list(bench.index)
NUMERIC = [c for c in FEATURES if c not in prep.CATEGORICAL_COLS]


@st.cache_data
def cost_optimal_threshold(model, ratio):
    """Threshold on CALIBRATED probability that minimises validation cost."""
    p = CALIB[model].predict(VAL[model])
    c = models.cost_curve(VAL["y_true"].values, p, ratio)
    return float(c.loc[c["cost"].idxmin(), "threshold"])


def predict(model, X):
    """Returns calibrated P(default) for a dataframe of applicants."""
    raw = PIPES[model].predict_proba(X[FEATURES])[:, 1]
    return CALIB[model].predict(raw)


def recompute_derived(row):
    """Keep engineered features consistent with the inputs the user typed."""
    r = row.copy()
    rate, n = r["int_rate"] / 1200, r["term"]
    r["installment"] = r["loan_amnt"] * rate / (1 - (1 + rate) ** -n)
    sg = r.get("sub_grade")
    if pd.notna(sg):
        r["grade"] = (int(sg) - 1) // 5 + 1
    inc = r["annual_inc"] if r["annual_inc"] > 0 else np.nan
    r["log_annual_inc"] = np.log1p(r["annual_inc"])
    r["loan_to_income"] = r["loan_amnt"] / inc
    r["installment_to_income"] = r["installment"] * 12 / inc
    return r


# ============================================================================
# Sidebar - global settings
# ============================================================================
st.sidebar.title("🏦 Loan Default Risk Studio")
st.sidebar.caption("Lending Club 2007–2018 · 200k borrowers · 10 models")
model = st.sidebar.selectbox("Model", MODEL_NAMES, index=0,
                             help="Sorted by test ROC-AUC (best first)")
ratio = st.sidebar.slider("Cost ratio  (approve a defaulter : decline a good borrower)", 1, 30, 3,
                          help="3:1 is measured from Lending Club's cash flows (a default loses ~47% of the loan, "
                               "a repaid loan earns ~16%). The project brief suggests 10:1 for a very cautious lender.")
thr = cost_optimal_threshold(model, ratio)
st.sidebar.metric("Decline threshold (cost-optimal)", f"{thr:.2f}")
st.sidebar.metric("Model test ROC-AUC", f"{bench.loc[model, 'ROC-AUC']:.4f}")
st.sidebar.caption("Probabilities are calibrated (Platt scaling fitted on the validation set). "
                   "The threshold minimises expected cost on the validation set for the chosen ratio.")

tabs = st.tabs(["🧾 Score an applicant", "🔁 What-if", "📊 Model comparison",
                "💰 Policy simulator", "📂 Batch scoring", "🖼️ Analysis gallery"])

# ============================================================================
# 1. Score an applicant
# ============================================================================
with tabs[0]:
    if "applicant" not in st.session_state:
        st.session_state.applicant = TEMPLATE.copy()
    c1, c2, _ = st.columns([1, 1, 3])
    if c1.button("Typical borrower"):
        st.session_state.applicant = TEMPLATE.copy()
    if c2.button("🎲 Random real test applicant"):
        st.session_state.applicant = X_TEST.sample(1).iloc[0]
    a = st.session_state.applicant.copy()

    def fit(col, lo, hi, default):
        """Keep a value inside the widget range (and replace missing values)."""
        v = pd.to_numeric(a.get(col), errors="coerce")
        return default if pd.isna(v) else min(max(v, lo), hi)

    for col, lo, hi, dflt in [("loan_amnt", 500, 40000, 10000), ("int_rate", 5.0, 31.0, 12.0),
                              ("sub_grade", 1, 35, 8), ("annual_inc", 0, 1_000_000, 65000),
                              ("emp_length", 0, 10, 5), ("fico", 600, 850, 700), ("dti", 0.0, 60.0, 18.0),
                              ("revol_util", 0.0, 150.0, 50.0), ("credit_history_years", 0.0, 60.0, 15.0),
                              ("inq_last_6mths", 0, 30, 0), ("delinq_2yrs", 0, 30, 0),
                              ("open_acc", 0, 80, 10), ("pub_rec", 0, 20, 0)]:
        a[col] = fit(col, lo, hi, dflt)

    st.subheader("Applicant details")
    f1, f2, f3, f4 = st.columns(4)
    grades = [f"{g}{i}" for g in "ABCDEFG" for i in range(1, 6)]
    with f1:
        st.markdown("**Loan**")
        loan_amnt = st.number_input("Loan amount ($)", 500, 40000, int(a["loan_amnt"]), step=500)
        term = st.radio("Term (months)", [36, 60], index=0 if a["term"] == 36 else 1, horizontal=True)
        sub_grade = st.selectbox("LC sub-grade", grades, index=int(a["sub_grade"]) - 1)
        int_rate = st.slider("Interest rate (%)", 5.0, 31.0, float(a["int_rate"]), 0.1)
        purposes = sorted(X_TRAIN["purpose"].unique())
        purpose = st.selectbox("Purpose", purposes, index=purposes.index(a["purpose"]) if a["purpose"] in purposes else 0)
    with f2:
        st.markdown("**Income & employment**")
        annual_inc = st.number_input("Annual income ($)", 0, 1_000_000, int(a["annual_inc"]), step=1000)
        emp_length = st.slider("Employment length (years, 10 = 10+)", 0, 10, int(np.nan_to_num(a["emp_length"], nan=5)))
        homes = ["MORTGAGE", "RENT", "OWN"]
        home = st.selectbox("Home ownership", homes, index=homes.index(a["home_ownership"]) if a["home_ownership"] in homes else 0)
        vs = sorted(X_TRAIN["verification_status"].unique())
        verif = st.selectbox("Income verification", vs, index=vs.index(a["verification_status"]) if a["verification_status"] in vs else 0)
    with f3:
        st.markdown("**Credit profile**")
        fico = st.slider("FICO score", 600, 850, int(a["fico"]))
        dti = st.slider("Debt-to-income ratio (%)", 0.0, 60.0, float(min(a["dti"], 60)), 0.1)
        revol_util = st.slider("Revolving utilisation (%)", 0.0, 150.0, float(np.nan_to_num(a["revol_util"], nan=50)), 0.5)
        chy = st.slider("Credit history (years)", 0.0, 60.0, float(np.nan_to_num(a["credit_history_years"], nan=15)), 0.5)
    with f4:
        st.markdown("**Recent behaviour**")
        inq = st.number_input("Credit inquiries, last 6 months", 0, 30, int(np.nan_to_num(a["inq_last_6mths"])))
        delinq = st.number_input("Delinquencies, last 2 years", 0, 30, int(np.nan_to_num(a["delinq_2yrs"])))
        open_acc = st.number_input("Open credit lines", 0, 80, int(np.nan_to_num(a["open_acc"], nan=10)))
        pub_rec = st.number_input("Public records", 0, 20, int(np.nan_to_num(a["pub_rec"])))

    row = a.copy()
    row.update({"loan_amnt": loan_amnt, "term": term, "sub_grade": grades.index(sub_grade) + 1,
                "int_rate": int_rate, "purpose": purpose, "annual_inc": annual_inc, "emp_length": emp_length,
                "home_ownership": home, "verification_status": verif, "fico": fico, "dti": dti,
                "revol_util": revol_util, "credit_history_years": chy, "inq_last_6mths": inq,
                "delinq_2yrs": delinq, "open_acc": open_acc, "pub_rec": pub_rec})
    row = recompute_derived(row)
    st.session_state.current_row = row
    X1 = pd.DataFrame([row])[FEATURES]
    for c in NUMERIC:
        X1[c] = pd.to_numeric(X1[c], errors="coerce")

    p = float(predict(model, X1)[0])
    decision = "DECLINE" if p >= thr else "APPROVE"
    st.divider()
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Probability of default", f"{p:.1%}")
    r2.metric("Decision", ("❌ " if decision == "DECLINE" else "✅ ") + decision)
    r3.metric("Threshold", f"{thr:.2f}", help=f"cost ratio {ratio}:1")
    r4.metric("Monthly instalment", f"${row['installment']:,.0f}")

    # all models side by side
    with st.expander("What do the other models say?"):
        allp = pd.DataFrame({"P(default)": [float(predict(m, X1)[0]) for m in MODEL_NAMES],
                             "Threshold": [cost_optimal_threshold(m, ratio) for m in MODEL_NAMES]}, index=MODEL_NAMES)
        allp["Decision"] = np.where(allp["P(default)"] >= allp["Threshold"], "DECLINE", "APPROVE")
        st.dataframe(allp.style.format({"P(default)": "{:.1%}", "Threshold": "{:.2f}"}), use_container_width=True)

    # explanation: replace each feature by its typical value and see how the risk changes
    st.subheader("Why? – what drives this prediction")
    st.caption("For each feature we replace the applicant's value by the typical (median / most common) "
               "training value. If the risk falls, that feature was pushing the risk **up**.")
    variants = pd.concat([X1] * len(FEATURES), ignore_index=True)
    for i, c in enumerate(FEATURES):
        variants.loc[i, c] = TEMPLATE[c]
    contrib = pd.Series(p - predict(model, variants), index=FEATURES)
    if contrib.abs().max() < 1e-4:
        st.info("This applicant *is* the typical borrower, so nothing differs from the reference. "
                "Change some inputs or load a random real applicant to see what drives the risk.")
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index[:12])[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh([f"{c} = {row[c]:.4g}" if isinstance(row[c], (int, float, np.number)) else f"{c} = {row[c]}" for c in top.index],
            top.values * 100, color=[BAD if v > 0 else GOOD for v in top.values])
    ax.axvline(0, color="k", lw=0.8); ax.set_xlabel("Contribution to P(default) (percentage points)")
    ax.set_title(f"Top drivers – {model}")
    st.pyplot(fig, use_container_width=False)

# ============================================================================
# 2. What-if analysis
# ============================================================================
with tabs[1]:
    st.subheader("What happens to the risk if one input changes?")
    row = st.session_state.get("current_row", TEMPLATE)
    feat = st.selectbox("Feature to vary", ["fico", "dti", "annual_inc", "loan_amnt", "int_rate", "revol_util",
                                            "credit_history_years", "inq_last_6mths", "emp_length"])
    chosen = st.multiselect("Models", MODEL_NAMES, default=MODEL_NAMES[:3] + ["Decision Tree", "Logistic Regression"])
    lo, hi = X_TRAIN[feat].quantile([0.01, 0.99])
    grid = np.linspace(lo, hi, 40)
    Xg = pd.DataFrame([row] * len(grid))[FEATURES]
    Xg[feat] = grid
    if feat == "int_rate":
        # interest rate and sub-grade go together at Lending Club: move the sub-grade with the rate
        # (nearest typical rate per sub-grade), otherwise we would create impossible applicants
        rate_by_sg = X_TRAIN.groupby("sub_grade")["int_rate"].median()
        Xg["sub_grade"] = [rate_by_sg.index[np.argmin(np.abs(rate_by_sg.values - r))] for r in grid]
    if feat in ("int_rate", "loan_amnt", "annual_inc"):
        Xg = pd.DataFrame([recompute_derived(r) for _, r in Xg.iterrows()])[FEATURES]
    for c in NUMERIC:
        Xg[c] = pd.to_numeric(Xg[c], errors="coerce")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, m in enumerate(chosen):
        ax.plot(grid, predict(m, Xg) * 100, lw=2, label=m)
    ax.axvline(row[feat], color="k", ls=":", lw=1, label="current value")
    ax.axhline(thr * 100, color=BAD, ls="--", lw=1, label=f"decline threshold ({model})")
    ax.set_xlabel(feat); ax.set_ylabel("P(default) %"); ax.legend(fontsize=8)
    st.pyplot(fig, use_container_width=False)
    st.caption("Tree-based models give step-shaped curves (they split on thresholds); logistic regression gives a smooth curve. "
               "When the interest rate is varied, the LC sub-grade and grade move with it, because they are set together.")

# ============================================================================
# 3. Model comparison
# ============================================================================
with tabs[2]:
    st.subheader("Benchmark on the 30,000-loan test set")
    cols = ["ROC-AUC", "PR-AUC", "KS", "F1", "Recall", "Precision", "Accuracy", "Brier",
            "Train time (s)", "Inference (ms / 1k rows)", "Size (MB)"]
    st.dataframe(bench[cols].style.format("{:.4f}").highlight_max(subset=["ROC-AUC", "PR-AUC", "KS", "F1"], color="#cde2fb"),
                 use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(6, 5))
        for m in MODEL_NAMES:
            fpr, tpr, _ = roc_curve(TEST["y_true"], TEST[m])
            ax.plot(fpr, tpr, lw=2.5 if m == model else 1, color=BAD if m == model else GREY,
                    label=m if m == model else None)
        ax.plot([0, 1], [0, 1], "k--", lw=1); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
        ax.set_title(f"ROC curves (highlighted: {model})"); ax.legend()
        st.pyplot(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(6, 5))
        for m, r in bench.iterrows():
            ax.scatter(r["Train time (s)"], r["ROC-AUC"], s=60, color=BAD if m == model else GOOD)
            ax.annotate(m, (r["Train time (s)"], r["ROC-AUC"]), fontsize=7, xytext=(4, 3), textcoords="offset points")
        ax.set_xscale("log"); ax.set_xlabel("Training time (s, log)"); ax.set_ylabel("ROC-AUC")
        ax.set_title("Accuracy vs. training cost")
        st.pyplot(fig)
    extra = {"Robustness – stability (CV & bootstrap)": "robust_stability.csv",
             "Robustness – trained ≤2015, tested later": "robust_time_shift.csv",
             "Cross-lender test (Prosper)": "cross_lender.csv",
             "Calibration (Brier before/after)": "calibration_all.csv"}
    for title, f in extra.items():
        if (MD / f).exists():
            with st.expander(title):
                st.dataframe(pd.read_csv(MD / f, index_col=0).round(4), use_container_width=True)

# ============================================================================
# 4. Policy simulator
# ============================================================================
with tabs[3]:
    st.subheader(f"Lending policy simulator – {model}, cost ratio {ratio}:1")
    y = TEST["y_true"].values
    p = CALIB[model].predict(TEST[model])
    money = pd.read_csv(MD / "test_money.csv", index_col=0).loc[TEST.index] if (MD / "test_money.csv").exists() else None
    t_user = st.slider("Decline threshold (try moving it away from the optimum)", 0.01, 0.99, float(round(thr, 2)), 0.01)
    curve = models.cost_curve(y, p, ratio)
    dec = p >= t_user
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Approval rate", f"{(~dec).mean():.1%}")
    m2.metric("Default rate of approved", f"{y[~dec].mean():.1%}", f"{(y[~dec].mean() - y.mean()) * 100:+.1f} pp vs approve-all",
              delta_color="inverse")
    m3.metric("Defaulters caught", f"{(dec & (y == 1)).sum() / (y == 1).sum():.1%}")
    m4.metric("Expected cost / applicant", f"{models.expected_cost(y, p, t_user, ratio, 1):.3f}")
    if money is not None:
        m5.metric("Realised net profit", f"${money['net'].values[~dec].sum() / 1e6:.2f}M",
                  f"{(money['net'].values[~dec].sum() - money['net'].sum()) / 1e6:+.2f}M vs approve-all")
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(curve["threshold"], curve["cost"], color=GOOD)
    ax.axvline(thr, color="k", ls="--", lw=1, label=f"cost-optimal ({thr:.2f})")
    ax.axvline(t_user, color=BAD, lw=2, label=f"your threshold ({t_user:.2f})")
    ax.set_xlabel("Decline threshold"); ax.set_ylabel("Expected cost per applicant"); ax.legend()
    st.pyplot(fig, use_container_width=False)
    memo = MD / "memo_head_of_risk.md"
    if memo.exists():
        with st.expander("📄 Memo to the Head of Risk"):
            st.markdown(memo.read_text(encoding="utf-8"))

# ============================================================================
# 5. Batch scoring
# ============================================================================
with tabs[4]:
    st.subheader("Score many applicants at once")
    st.markdown("Upload a CSV in the **original Lending Club format** (same columns as the Kaggle file). "
                "It is cleaned with exactly the same code as the training data (`src/prep.py`).")
    sample = MD / "sample_raw_applicants.csv"
    if sample.exists():
        st.download_button("Download a sample file (300 real applicants)", sample.read_bytes(), "sample_applicants.csv")
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        raw = pd.read_csv(up, low_memory=False)
        Xb, _, _ = prep.clean_and_engineer(raw.drop(columns=[prep.TARGET], errors="ignore"), keep_cols=FEATURES)
        for c in NUMERIC:
            Xb[c] = pd.to_numeric(Xb[c], errors="coerce")
        pb = predict(model, Xb)
        out = pd.DataFrame({"id": raw.get("id", pd.Series(range(len(raw)))).values,
                            "loan_amnt": Xb["loan_amnt"].values, "grade": Xb["grade"].map(dict(enumerate("ABCDEFG", 1))).values,
                            "P(default)": pb.round(4), "decision": np.where(pb >= thr, "DECLINE", "APPROVE")})
        if "loan_status" in raw:
            out["actual outcome"] = raw["loan_status"].values
        b1, b2, b3 = st.columns(3)
        b1.metric("Applicants", len(out)); b2.metric("Approved", f"{(out.decision == 'APPROVE').mean():.1%}")
        b3.metric("Average P(default)", f"{pb.mean():.1%}")
        st.dataframe(out, use_container_width=True, height=350)
        st.download_button("Download decisions", out.to_csv(index=False).encode(), "decisions.csv")

# ============================================================================
# 6. Gallery of analysis figures
# ============================================================================
with tabs[5]:
    sections = {"EDA": "eda_", "Benchmark & PCA": ("benchmark", "pca", "decision"),
                "A · Ablation": "A_", "B · Visualisation": "B_", "C · Efficiency": "C_",
                "D · Robustness": "D_", "E · Error analysis": "E_", "F · Explainability": "F_",
                "Extensions": "X_"}
    sec = st.radio("Section", list(sections), horizontal=True)
    prefixes = sections[sec] if isinstance(sections[sec], tuple) else (sections[sec],)
    figs = sorted(f for f in prep.FIG_DIR.glob("*.png") if f.name.startswith(prefixes))
    for f in figs:
        st.markdown(f"**{f.stem}**")
        st.image(str(f), use_container_width=True)
