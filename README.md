# Predicting Loan Defaults — ML Project

Predict which Lending Club borrowers will default, using only information available **at application time**.

## Folder layout

| Path | What it is | Owner |
|---|---|---|
| `src/prep.py` | Loading, sampling, leakage removal, cleaning, feature engineering, preprocessing pipeline | Varun |
| `src/models.py` | The 10 models, metrics, timing, cost functions | Yashwanth |
| `src/plot_style.py` | Shared colours / figure saving | Rishi |
| `notebooks/01_eda_preprocessing.ipynb` | EDA, leakage proof, missing values, split | Rishi |
| `notebooks/02_model_benchmarking.ipynb` | PCA, Decision Tree, Random Forest, AdaBoost, Gradient Boosting, XGBoost, LightGBM, CatBoost (+ LR baseline) | Yashwanth |
| `notebooks/03_analyses_B_C.ipynb` | B Visualisation · C Efficiency | Sankalp |
| `notebooks/04_analysis_E.ipynb` | E Error analysis | Rajdeep |
| `notebooks/05_extensions.ipynb` | Calibration, cost-sensitive lending + memo, fairness, Prosper cross-lender test | Rajdeep |
| `app/app.py` | Streamlit UI | Varun |
| `figures/` | every figure (used by the report) | from each notebook's owner |
| `models/` | trained models + result tables | from each notebook's owner |
| `report/report.tex` | LaTeX report | everyone, one section each |

## How to run

1. Install the packages:

   ```
   pip install -r requirements.txt
   ```

2. Put the data in `data/`:
   - `accepted_2007_to_2018Q4.csv.gz` from Kaggle, dataset `wordsforthewise/lending-club`.
   - `prosperLoanData.csv` from Kaggle, dataset `henryokam/prosper-loan-data`.

3. Run the notebooks in order, 01 → 05. Notebook 01 takes about 5 minutes the first time, because it reads the 1.6 GB file. After that it reads the cached `data/lc_sample.csv`.

4. Start the UI:

   ```
   streamlit run app/app.py
   ```

## Main results (test set, 30,000 loans)

| Model | ROC-AUC | PR-AUC | KS | Train time |
|---|---|---|---|---|
| XGBoost | **0.732** | **0.402** | **0.343** | 10 s |
| CatBoost | 0.732 | 0.401 | 0.343 | 13 s |
| LightGBM | 0.731 | 0.400 | 0.342 | 8 s |
| Gradient Boosting (sklearn) | 0.729 | 0.398 | 0.337 | 443 s |
| Logistic Regression | 0.726 | 0.389 | 0.339 | 8 s |
| Random Forest | 0.723 | 0.388 | 0.330 | 21 s |
| AdaBoost | 0.722 | 0.389 | 0.326 | 447 s |
| PCA + Logistic Regression | 0.721 | 0.380 | 0.331 | 5 s |
| PCA + Random Forest | 0.718 | 0.378 | 0.326 | 46 s |
| Decision Tree | 0.700 | 0.356 | 0.294 | 13 s |

Highlights:
- **Leakage:** with post-loan columns, a single column alone reaches an AUC of 0.94. Without them, the realistic ceiling is about 0.73.
- **Visualisation:** across models, the lowest predicted-risk decile defaults at around 4–5%, while the highest defaults at around 46–48%.
- **Efficiency:** logistic regression has the smallest saved pipeline. Random forest has the largest.
- **Error analysis:** the models tend to misclassify the same borrowers, and the type of error varies by lending grade.
- **Cost ratio:** the cash flows in the data imply a ratio of about **3:1**, not 10:1. With the cost-optimal threshold, the realised profit on the test loans rises by **52%**: $18.6M vs. $12.2M when approving everyone.

## The app (`streamlit run app/app.py`)

| Tab | What it does |
|---|---|
| Score an applicant | Gives the probability of default, an approve/decline decision and the main drivers of that decision. You can choose any of the 10 models. |
| What-if | Changes one input and plots how the risk changes, for several models at once. |
| Model comparison | Shows the benchmark table, ROC curves, accuracy vs. training time, calibration and cross-lender results. |
| Policy simulator | Lets you set the cost ratio and threshold, then shows approval rate, default rate and profit. Includes the memo to the Head of Risk. |
| Batch scoring | Scores an uploaded CSV in Lending Club format and lets you download the decisions. |
| Analysis gallery | Shows figures for B (data and prediction visualisation), C (model efficiency) and E (error analysis). |

## Key design decisions

- **Sample:** 200,000 finished loans (Fully Paid vs. Charged Off/Default), stratified on the target, seed 42.
- **Leakage:** 40 columns that are only known after a loan is issued are removed (`prep.LEAKAGE_COLS`). Notebook 01 proves the leakage with single-column AUCs.
- **Missing values:**
  - "Months since…" columns: missing means the event never happened, so we add a flag and fill with 300.
  - Columns more than 50% empty are dropped.
  - Everything else gets median imputation plus a missing-indicator column.
- **Split:** 70/15/15, stratified. The threshold and the calibration are chosen on the validation set. The test set is used only for the final numbers.
- **Imbalance:** class weights / `scale_pos_weight`, plus a decision threshold tuned on the validation set.
- **Retraining experiments:** analysis C measures training time on stratified subsets from 5,000 to 40,000 rows and uses the benchmark for full-size training times. The Prosper experiment uses the same stratified 25,000-row Lending Club subset for every model.
