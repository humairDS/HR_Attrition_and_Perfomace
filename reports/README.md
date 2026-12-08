# Reports

| File | What it is |
|---|---|
| [HR_Attrition_Report.pdf](HR_Attrition_Report.pdf) | The full project report (13 pages): executive summary, data cleaning decisions, exploratory analysis, statistical tests, models, fairness audit, recommendations, limitations and a glossary of terms. |
| [figures/](figures/) | The charts used in the report, as PNG files. |
| [build_report.py](build_report.py) | The script that builds the PDF and the figures. |

## Figures

| Figure | Shows |
|---|---|
| `01_attrition_by_group.png` | Attrition rate by overtime, travel, marital status, job level, department and job role |
| `02_overtime_ci.png` | Overtime vs no-overtime attrition, with 95% confidence intervals |
| `03_leavers_vs_stayers.png` | Average age, experience, tenure and income for leavers vs stayers |
| `04_effect_sizes.png` | Effect sizes (Cramér's V, Cohen's d) for every factor tested |
| `05_roc_confusion.png` | ROC curve and confusion matrix for the final model on the test set |
| `06_odds_ratios.png` | The strongest drivers in the final model, as odds ratios |
| `07_fairness_recall.png` | Share of real leavers the model catches, by gender, age group and marital status |

## Rebuilding the report

The script recomputes every number from the cleaned data, so the report always matches the notebooks.

```bash
# from the project root, after running notebooks/01_cleaning.ipynb
python reports/build_report.py
```
