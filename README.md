# HR Attrition: Data Cleaning, Statistical Testing & Predictive Modeling

**Business question:** Why do employees leave, and how should HR act on it responsibly?

**Tools:** Python (pandas, NumPy, SciPy, statsmodels, scikit-learn, seaborn, matplotlib), Jupyter

**Full report:** [reports/HR_Attrition_Report.pdf](reports/HR_Attrition_Report.pdf), a 13-page explanation of every step, with charts and a glossary.

**Data:** [IBM HR Analytics Employee Attrition & Performance](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset) (Kaggle): 1,470 employees, 35 columns. This is a **fictional dataset created by IBM data scientists**, so the findings illustrate the method and do not describe a real company.

> **Disclosure:** the original dataset is almost perfectly clean. To demonstrate data cleaning, I added common data-quality problems with `make_messy_data.py` (fixed random seed 42). The issues I detected matched what was injected.

---

## Key findings

Overall attrition is **16.1%** (237 of 1,470 employees).

![Attrition rate by group](images/attrition_by_category.png)

1. **Overtime is the strongest single signal.** 30.5% of employees who work overtime left vs 10.4% of those who don't (95% CIs 26.3-35.1% and 8.7-12.4%).
2. **Some roles and conditions stand out.** Sales Representatives (39.8%, 33 of 83) and Laboratory Technicians (23.9%) leave most; Research Directors least (2.5%, 2 of 80). Frequent travellers leave at 24.9% vs 8.0% for non-travellers; single employees at 25.5% vs 10.1% for divorced.
3. **Leavers are earlier in their careers.** On average they are about 4 years younger (33.5 vs 37.5), have 3.6 fewer years of total experience (8.2 vs 11.9), 2.2 fewer years at the company (5.1 vs 7.4) and earn about 2,030 less per month (4,807 vs 6,835). These factors move together, so they describe one "early-career" pattern, not five separate causes.
4. **No clear link** between attrition and gender (p = 0.29) or years since last promotion (tests disagree, interval includes 0).
5. **No single factor explains attrition.** The strongest effects are small to medium (Cramer's V up to 0.24, Cohen's d up to about 0.5), so a combined model is needed.

All results are **associations, not causes**.

## Statistical tests

Chi-square tests for categorical factors and Welch t-tests (with Mann-Whitney as a check) for numeric ones, with effect sizes and 95% confidence intervals. With 14 tests, I treated p < 0.004 (Bonferroni) as solid. Overtime, job role, job level, marital status, business travel, income, age, total working years and years at company passed; department, distance from home and education field were borderline or weak.

## Models

| Model | Cross-validated ROC-AUC | Cross-validated recall |
|---|---|---|
| A: Logistic regression, all features | 0.825 ± 0.032 | 0.730 ± 0.077 |
| **B: Logistic regression, without Age, Gender, MaritalStatus (final)** | **0.822 ± 0.031** | **0.733 ± 0.069** |
| Decision tree (depth 3) | 0.710 ± 0.044 | not evaluated |

- 5-fold stratified cross-validation repeated 3 times on the training set, with `class_weight="balanced"` because only 16% of employees leave. Accuracy is not used as the main metric: always predicting "stays" would score 84%.
- Held-out test set (294 employees, 47 leavers) for Model B: ROC-AUC 0.783, recall 0.64, precision 0.37. This split is small and noisy, so the cross-validated figures are the main result.
- Dropping the sensitive features cost no measurable performance.
- The tree and the logistic model agree on the main drivers (total experience, overtime, number of past employers, job level, stock options).

**Strongest drivers in the final model (odds ratios, holding other features fixed):** overtime (4.8), frequent travel (4.5 vs no travel), Laboratory Technician (5.4) and Sales Representative (3.9) roles (both vs Healthcare Representative). Protective: more total experience (0.41 per standard deviation), stock option level (0.64), environment satisfaction (0.66), job satisfaction (0.69), more years with the current manager (0.67).

## Fairness audit

Share of real leavers the final model catches, using cross-validated predictions for all 1,470 employees:

| Group | Recall |
|---|---|
| Female / Male | 74.7% / 70.0% |
| Age 18-29 / 30-39 | 80.7% / 75.5% |
| Age 40-49 / 50+ | 54.5% / 45.5% (small groups: 33 and 22 leavers) |
| Divorced / Single / Married | 81.8% / 79.2% / 57.1% |

The model works much better for younger and single employees than for older and married ones, even though Age and MaritalStatus were excluded (other features act as proxies). It should **not** be used to decide who receives retention support.

## Recommendations

1. **Review overtime and travel workload** for Laboratory Technicians and Sales Representatives, the highest-risk roles.
2. **Strengthen early-career retention:** career paths, pay review for junior staff, and stock option eligibility.
3. **Monitor satisfaction and manager relationships**, which are associated with staying.
4. **Use the model only for group-level planning**, and use surveys or exit interviews to understand why older employees leave, since the model is weakest for them.

## Data cleaning decisions

| Issue found | Count | Decision |
|---|---|---|
| Exact duplicate rows | 25 | Dropped (1,495 -> 1,470 rows) |
| Inconsistent Attrition labels (yes/Y/no/N) | several dozen | Standardized to Yes/No |
| Inconsistent Department labels (R&D, SALES, stray spaces) | several dozen | Trimmed and mapped to 3 names |
| MonthlyIncome stored as text ("$5,993") | column type was text | Stripped symbols, converted to numbers |
| Impossible ages (5, 150, 999) | 3 | Set to missing (valid range 18-70) |
| Negative total working years | 3 | Set to missing |
| Income more than 3x the median of its job level | 5 | Set to missing (a group-based rule, because a plain IQR rule flags genuine senior salaries) |
| Missing values (after setting invalid values to missing) | Age 32, MonthlyIncome 49, TotalWorkingYears 3, JobSatisfaction 58 | Median by job level (numeric), most frequent value (JobSatisfaction), plus `_was_missing` flag columns |
| Constant columns | 3 | Dropped (EmployeeCount, StandardHours, Over18) |

After filling, I re-checked that years at the company never exceeded total working years and that age and experience were consistent.

## Limitations
- Fictional data, small sample (237 leavers), and no time dimension (we cannot tell when people left or forecast ahead).
- Imputation used the full dataset before the train/test split, a minor leakage risk given the small share of missing values.
- Associations only; correlated features (income, level, experience) make individual odds ratios unstable.
- The default 0.5 decision threshold was not tuned to HR's real costs of false alarms and missed leavers.
- Fairness audit groups are small for ages 40+.

## Ethics and privacy
- Used for group-level planning, never for decisions about an individual's pay, promotion or dismissal.
- Sensitive attributes (Age, Gender, MaritalStatus) were excluded from the final model, and a fairness audit was run.
- Employees should be told such analysis exists, and flagged groups should receive support, not penalties.

## Repository structure
```
HR_Attrition_and_Perfomace/
  README.md
  requirements.txt
  make_messy_data.py          # injects data-quality problems into the Kaggle file
  notebooks/
    01_cleaning.ipynb
    02_analysis.ipynb
    03_modeling.ipynb
  images/                     # charts produced by the notebooks
  reports/
    HR_Attrition_Report.pdf   # full written report
    figures/                  # report charts
    build_report.py           # rebuilds the report from the cleaned data
```
To reproduce: `pip install -r requirements.txt`, download the Kaggle dataset into `data/raw/`, run `python make_messy_data.py`, then run the notebooks in order. Rebuild the report with `python reports/build_report.py`. Raw and cleaned data are not included in this repository.

## Author
Humair Basheer | [LinkedIn](https://www.linkedin.com/in/humairbasheer/) | [email](mailto:humairbashiryousufi@gmail.com)
