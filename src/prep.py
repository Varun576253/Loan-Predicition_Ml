"""
prep.py - all data loading and cleaning for the Loan Default project.

Every notebook AND the Streamlit app import from this file, so the data is
always cleaned in exactly the same way.

Main steps
----------
1. load_lending_club()   : read the big Kaggle CSV, keep only finished loans,
                           take a stratified random sample (default 200,000 rows)
2. clean_and_engineer()  : drop leakage columns, fix data types, create new features
3. build_preprocessor()  : sklearn ColumnTransformer (impute + scale + one-hot)
4. split_data()          : stratified train / validation / test split
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
MODEL_DIR = PROJECT_DIR / "models"
FIG_DIR = PROJECT_DIR / "figures"
for d in (DATA_DIR, MODEL_DIR, FIG_DIR):
    d.mkdir(exist_ok=True)

RANDOM_STATE = 42          # one seed everywhere -> reproducible results
SAMPLE_SIZE = 200_000      # number of borrowers we keep
TARGET = "default"         # 1 = Charged Off / Default, 0 = Fully Paid

# ----------------------------------------------------------------------------
# 1. Which loans count as "good" (0) and "bad" (1)
# ----------------------------------------------------------------------------
# "Current" / "Late" loans have NOT finished yet, so we do not know their
# final outcome -> they are removed.
GOOD_STATUS = ["Fully Paid",
               "Does not meet the credit policy. Status:Fully Paid"]
BAD_STATUS = ["Charged Off", "Default",
              "Does not meet the credit policy. Status:Charged Off"]

# ----------------------------------------------------------------------------
# 2. LEAKAGE columns: only known AFTER the loan was issued.
#    Using them would "reveal the answer" (e.g. recoveries > 0 only happens
#    when a loan has already defaulted).
# ----------------------------------------------------------------------------
LEAKAGE_COLS = [
    # payments received after the loan was issued
    "out_prncp", "out_prncp_inv", "total_pymnt", "total_pymnt_inv",
    "total_rec_prncp", "total_rec_int", "total_rec_late_fee",
    "last_pymnt_d", "last_pymnt_amnt", "next_pymnt_d",
    # recovery / collection after charge-off
    "recoveries", "collection_recovery_fee",
    # credit information pulled later in the loan's life
    "last_credit_pull_d", "last_fico_range_high", "last_fico_range_low",
    # hardship / settlement programmes (only for borrowers in trouble)
    "hardship_flag", "hardship_type", "hardship_reason", "hardship_status",
    "deferral_term", "hardship_amount", "hardship_start_date",
    "hardship_end_date", "payment_plan_start_date", "hardship_length",
    "hardship_dpd", "hardship_loan_status",
    "orig_projected_additional_accrued_interest",
    "hardship_payoff_balance_amount", "hardship_last_payment_amount",
    "debt_settlement_flag", "debt_settlement_flag_date", "settlement_status",
    "settlement_date", "settlement_amount", "settlement_percentage",
    "settlement_term",
    # payment plan flag and investor-funded amount (set during/after funding)
    "pymnt_plan", "funded_amnt", "funded_amnt_inv",
]

# Columns that are IDs, free text or too high-cardinality to be useful
USELESS_COLS = ["id", "member_id", "url", "desc", "emp_title", "title",
                "zip_code", "policy_code"]

# "Months since last X" columns: missing means the event NEVER happened.
# This is information, not noise -> we keep it with a flag (see below).
MONTHS_SINCE_COLS = [
    "mths_since_last_delinq", "mths_since_last_record",
    "mths_since_last_major_derog", "mths_since_recent_bc_dlq",
    "mths_since_recent_revol_delinq", "mths_since_recent_inq",
    "mths_since_recent_bc", "mths_since_rcnt_il",
]

# Columns that will be treated as categories (one-hot encoded)
CATEGORICAL_COLS = ["home_ownership", "verification_status", "purpose",
                    "addr_state", "initial_list_status", "application_type"]

MISSING_DROP_THRESHOLD = 0.50   # drop columns with > 50% missing values
NEVER_VALUE = 300               # months (25 years) used for "event never happened"


# ============================================================================
# Loading
# ============================================================================
def find_lending_club_file():
    """Return the path of the Lending Club 'accepted' CSV inside data/."""
    candidates = sorted(DATA_DIR.rglob("accepted_2007_to_2018*.csv*"))
    if not candidates:
        raise FileNotFoundError(
            "Put accepted_2007_to_2018Q4.csv(.gz) from Kaggle "
            "(wordsforthewise/lending-club) inside the data/ folder.")
    # prefer the un-zipped csv if both exist
    candidates.sort(key=lambda p: p.suffix != ".csv")
    return candidates[0]


def load_lending_club(sample_size=SAMPLE_SIZE, use_cache=True):
    """
    Read the Lending Club file in chunks (it has 2.26M rows), keep only
    finished loans and return a stratified random sample.

    The sample is cached in data/lc_sample.csv so later runs are fast.
    """
    cache = DATA_DIR / "lc_sample.csv"
    if use_cache and cache.exists():
        return pd.read_csv(cache, low_memory=False)

    path = find_lending_club_file()
    finished = []
    for chunk in pd.read_csv(path, chunksize=250_000, low_memory=False):
        chunk = chunk[chunk["loan_status"].isin(GOOD_STATUS + BAD_STATUS)]
        # drop long text columns early to save memory
        chunk = chunk.drop(columns=[c for c in ["url", "desc", "emp_title", "title"]
                                    if c in chunk])
        finished.append(chunk)
    df = pd.concat(finished, ignore_index=True)
    n_finished = len(df)

    df[TARGET] = df["loan_status"].isin(BAD_STATUS).astype(int)
    full_rate = float(df[TARGET].mean())

    # Stratified sample: keeps the default rate exactly the same as the
    # full population of finished loans.
    if sample_size and sample_size < len(df):
        df, _ = train_test_split(df, train_size=sample_size,
                                 stratify=df[TARGET],
                                 random_state=RANDOM_STATE)
    df = df.reset_index(drop=True)
    df.to_csv(cache, index=False)
    # remember how big the full population was (reported in EDA)
    pd.Series({"n_finished_loans": n_finished,
               "full_default_rate": full_rate,
               "sample_default_rate": float(df[TARGET].mean())}).to_json(
        DATA_DIR / "lc_sample_info.json")
    return df


# ============================================================================
# Cleaning + feature engineering
# ============================================================================
def _parse_month(s):
    """'Dec-2015' -> Timestamp"""
    return pd.to_datetime(s, format="%b-%Y", errors="coerce")


def clean_and_engineer(df, drop_threshold=MISSING_DROP_THRESHOLD,
                       keep_cols=None):
    """
    Clean the raw Lending Club rows and create model-ready features.

    Parameters
    ----------
    df : raw dataframe (output of load_lending_club)
    drop_threshold : drop numeric columns with more missing values than this
    keep_cols : if given, keep exactly these feature columns (used so the test
                set / the app get the same columns as the training set)

    Returns
    -------
    X (features dataframe), y (target series or None), issue_date (series)
    """
    df = df.copy()
    y = df[TARGET].astype(int) if TARGET in df.columns else None
    issue_date = _parse_month(df["issue_d"]) if "issue_d" in df else None

    # ---- 1. remove leakage, IDs, text, target-related columns ------------
    drop = LEAKAGE_COLS + USELESS_COLS + ["loan_status", TARGET]
    # joint-application / second-applicant columns are ~95% empty
    drop += [c for c in df.columns if c.startswith("sec_app_")
             or c.endswith("_joint") or c == "revol_bal_joint"]
    df = df.drop(columns=[c for c in drop if c in df.columns])

    # ---- 2. convert text columns to numbers -----------------------------
    # term: " 36 months" -> 36
    if "term" in df:
        df["term"] = df["term"].astype(str).str.extract(r"(\d+)")[0].astype(float)
    # int_rate / revol_util may be "13.5%" in some versions of the file
    for c in ["int_rate", "revol_util"]:
        if c in df and df[c].dtype == object:
            df[c] = df[c].str.rstrip("%").astype(float)
    # emp_length: "10+ years" -> 10, "< 1 year" -> 0
    if "emp_length" in df:
        el = df["emp_length"].astype(str)
        el = el.str.replace("< 1", "0", regex=False).str.extract(r"(\d+)")[0]
        df["emp_length"] = el.astype(float)
    # grade A..G -> 1..7 and sub_grade A1..G5 -> 1..35 (ordinal: order matters)
    if "grade" in df:
        df["grade"] = df["grade"].map({g: i + 1 for i, g in enumerate("ABCDEFG")})
    if "sub_grade" in df:
        df["sub_grade"] = df["sub_grade"].apply(
            lambda s: ("ABCDEFG".index(s[0]) * 5 + int(s[1]))
            if isinstance(s, str) else np.nan)

    # ---- 3. new features --------------------------------------------------
    if "earliest_cr_line" in df and issue_date is not None:
        first_credit = _parse_month(df["earliest_cr_line"])
        df["credit_history_years"] = (issue_date - first_credit).dt.days / 365.25
    df = df.drop(columns=[c for c in ["earliest_cr_line", "issue_d"] if c in df])

    if {"fico_range_low", "fico_range_high"} <= set(df.columns):
        df["fico"] = (df["fico_range_low"] + df["fico_range_high"]) / 2
        df = df.drop(columns=["fico_range_low", "fico_range_high"])

    inc = df["annual_inc"].replace(0, np.nan)
    df["loan_to_income"] = df["loan_amnt"] / inc
    df["installment_to_income"] = df["installment"] * 12 / inc
    df["log_annual_inc"] = np.log1p(df["annual_inc"])

    # ---- 4. "months since" columns: missing = never happened -------------
    for c in MONTHS_SINCE_COLS:
        if c in df:
            df[f"{c}_never"] = df[c].isna().astype(int)   # keep the information
            # "never" = a very long time ago -> fill with a large fixed value
            df[c] = df[c].fillna(NEVER_VALUE)

    # ---- 5. drop columns that are mostly empty ----------------------------
    if keep_cols is None:
        miss = df.isna().mean()
        too_empty = miss[miss > drop_threshold].index.tolist()
        df = df.drop(columns=too_empty)
        # drop constant columns
        constant = [c for c in df if df[c].nunique(dropna=False) <= 1]
        df = df.drop(columns=constant)
    else:
        for c in keep_cols:
            if c not in df:
                df[c] = np.nan
        df = df[keep_cols]

    # categorical columns must be strings for the one-hot encoder
    for c in CATEGORICAL_COLS:
        if c in df:
            df[c] = df[c].astype(str)

    # any other leftover text column (rare) -> drop
    if keep_cols is None:
        leftover = [c for c in df.select_dtypes("object") if c not in CATEGORICAL_COLS]
        df = df.drop(columns=leftover)

    return df, y, issue_date


# ============================================================================
# Preprocessing pipeline (fitted on TRAIN only -> no leakage from test set)
# ============================================================================
def get_column_types(X):
    cat = [c for c in CATEGORICAL_COLS if c in X.columns]
    num = [c for c in X.columns if c not in cat]
    return num, cat


def build_preprocessor(X, scale=True, add_indicator=True):
    """
    Numeric  : median imputation (+ missing-indicator columns) and scaling
    Category : most-frequent imputation and one-hot encoding
               (rare categories < 1% merged into 'infrequent')
    """
    num, cat = get_column_types(X)
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=add_indicator))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    numeric = Pipeline(num_steps)
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=0.01, sparse_output=False)),
    ])
    return ColumnTransformer([("num", numeric, num), ("cat", categorical, cat)],
                             verbose_feature_names_out=False)


# ============================================================================
# Train / validation / test split
# ============================================================================
def split_data(X, y, test_size=0.15, val_size=0.15):
    """Stratified 70 / 15 / 15 split."""
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE)
    rel_val = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=rel_val, stratify=y_tmp, random_state=RANDOM_STATE)
    return X_train, X_val, X_test, y_train, y_val, y_test


# Human-readable groups of features (used in ablation + the report)
FEATURE_GROUPS = {
    "LC risk grade (grade, sub_grade, int_rate)": ["grade", "sub_grade", "int_rate"],
    "Loan terms (amount, term, installment, purpose)":
        ["loan_amnt", "term", "installment", "purpose", "loan_to_income",
         "installment_to_income"],
    "Income & employment":
        ["annual_inc", "log_annual_inc", "emp_length", "verification_status",
         "home_ownership"],
    "Credit score & history":
        ["fico", "credit_history_years", "delinq_2yrs", "inq_last_6mths",
         "pub_rec", "pub_rec_bankruptcies", "mths_since_last_delinq",
         "mths_since_last_record", "mths_since_last_delinq_never",
         "mths_since_last_record_never"],
    "Debt & utilisation":
        ["dti", "revol_bal", "revol_util", "bc_util", "tot_cur_bal",
         "total_rev_hi_lim", "avg_cur_bal", "bc_open_to_buy", "all_util",
         "il_util", "total_bal_ex_mort", "tot_hi_cred_lim", "total_bc_limit",
         "total_il_high_credit_limit"],
}
