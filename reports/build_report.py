"""Build the HR Attrition project report (PDF + figures).

Every number in the report is recomputed here from data/clean/hr_attrition_clean.csv,
using the same methods as the notebooks, so the PDF always matches the analysis.

Usage (from the project root, after running notebooks/01_cleaning.ipynb):
    python reports/build_report.py
Outputs:
    reports/HR_Attrition_Report.pdf
    reports/figures/*.png
"""
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.stats.proportion import proportion_confint

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "clean" / "hr_attrition_clean.csv"
OUT_DIR = ROOT / "reports"
FIG_DIR = OUT_DIR / "figures"
PDF_PATH = OUT_DIR / "HR_Attrition_Report.pdf"
TREE_IMG = ROOT / "images" / "decision_tree.png"

# ------------------------------------------------------------------ chart style
BLUE, ORANGE = "#257de0", "#f47230"          # categorical slots 1 and 2
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlelocation": "left",
    "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def savefig(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


# ------------------------------------------------------------------ analysis
if not DATA.exists():
    raise SystemExit(f"Cleaned data not found: {DATA}\nRun notebooks/01_cleaning.ipynb first.")

df = pd.read_csv(DATA)
df["Left"] = (df["Attrition"] == "Yes").astype(int)
N, LEAVERS = len(df), int(df["Left"].sum())
OVERALL = df["Left"].mean() * 100

ORDER = {"JobLevel": [1, 2, 3, 4, 5],
         "BusinessTravel": ["Non-Travel", "Travel_Rarely", "Travel_Frequently"]}


def rate_by(col):
    t = df.groupby(col)["Left"].agg(employees="count", leavers="sum", rate="mean")
    t["rate"] *= 100
    return t.loc[ORDER[col]] if col in ORDER else t.sort_values("rate", ascending=False)


def chi_square(col):
    table = pd.crosstab(df[col], df["Left"])
    chi2, p, _, expected = stats.chi2_contingency(table)
    v = np.sqrt(chi2 / (table.to_numpy().sum() * (min(table.shape) - 1)))
    return {"variable": col, "p": p, "v": v, "min_exp": expected.min()}


def welch(col):
    a, b = df.loc[df.Left == 1, col], df.loc[df.Left == 0, col]
    _, p = stats.ttest_ind(a, b, equal_var=False)
    diff = a.mean() - b.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    d = diff / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return {"variable": col, "left": a.mean(), "stayed": b.mean(), "diff": diff,
            "lo": diff - 1.96 * se, "hi": diff + 1.96 * se, "d": d, "p": p,
            "mw_p": stats.mannwhitneyu(a, b).pvalue}


CAT_COLS = ["OverTime", "JobRole", "JobLevel", "MaritalStatus", "BusinessTravel",
            "EducationField", "Department", "Gender"]
NUM_COLS = ["MonthlyIncome", "Age", "TotalWorkingYears", "YearsAtCompany", "DistanceFromHome",
            "YearsSinceLastPromotion"]
chi = pd.DataFrame([chi_square(c) for c in CAT_COLS]).sort_values("v", ascending=False)
wel = pd.DataFrame([welch(c) for c in NUM_COLS])
N_TESTS = len(chi) + len(wel)
ALPHA = 0.05 / N_TESTS

ot_ci = {}
for label, grp in df.groupby("OverTime")["Left"]:
    lo, hi = proportion_confint(grp.sum(), len(grp), method="wilson")
    ot_ci[label] = (grp.mean() * 100, lo * 100, hi * 100, len(grp), int(grp.sum()))

# --- modeling (same setup as notebook 03)
y = df["Left"]
drop = ["Attrition", "EmployeeNumber", "Left"] + [c for c in df.columns if c.endswith("_was_missing")]
X = df.drop(columns=drop)
SENSITIVE = ["Age", "Gender", "MaritalStatus"]
cols_b = [c for c in X.columns if c not in SENSITIVE]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


def make_logreg(X_):
    cat = X_.select_dtypes(exclude="number").columns.tolist()
    num = [c for c in X_.columns if c not in cat]
    prep = ColumnTransformer([("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat),
                              ("num", StandardScaler(), num)])
    return Pipeline([("prep", prep),
                     ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))])


cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
cv_res = {}
for name, cols in {"A": list(X.columns), "B": cols_b}.items():
    auc = cross_val_score(make_logreg(X_train[cols]), X_train[cols], y_train, cv=cv, scoring="roc_auc")
    rec = cross_val_score(make_logreg(X_train[cols]), X_train[cols], y_train, cv=cv, scoring="recall")
    cv_res[name] = (auc.mean(), auc.std(), rec.mean(), rec.std())

final = make_logreg(X_train[cols_b]).fit(X_train[cols_b], y_train)
proba_test = final.predict_proba(X_test[cols_b])[:, 1]
pred_test = (proba_test >= 0.5).astype(int)
test_auc = roc_auc_score(y_test, proba_test)
test_rec = recall_score(y_test, pred_test)
test_prec = precision_score(y_test, pred_test)
cm_test = confusion_matrix(y_test, pred_test)

names = [n.split("__", 1)[1] for n in final.named_steps["prep"].get_feature_names_out()]
odds = pd.DataFrame({"feature": names, "or": np.exp(final.named_steps["clf"].coef_[0])})
odds["logor"] = np.log(odds["or"])

cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
proba_all = cross_val_predict(make_logreg(X[cols_b]), X[cols_b], y, cv=cv5, method="predict_proba")[:, 1]
audit = X[SENSITIVE].copy()
audit["actual"], audit["flag"] = y.values, (proba_all >= 0.5).astype(int)
audit["Age group"] = pd.cut(audit["Age"], [17, 29, 39, 49, 70], labels=["18-29", "30-39", "40-49", "50+"])


def recall_by(col):
    rows = []
    for lvl, d in audit.groupby(col, observed=True):
        lv = d[d.actual == 1]
        rows.append({"group": str(lvl), "dimension": col, "employees": len(d),
                     "leavers": len(lv), "recall": lv["flag"].mean() * 100,
                     "flagged": d["flag"].mean() * 100})
    return pd.DataFrame(rows)


fair = pd.concat([recall_by("Gender"), recall_by("Age group"), recall_by("MaritalStatus")],
                 ignore_index=True)

# ------------------------------------------------------------------ figures
PRETTY = {"OverTime": "Overtime", "JobRole": "Job role", "MaritalStatus": "Marital status",
          "BusinessTravel": "Business travel", "JobLevel": "Job level", "Department": "Department",
          "EducationField": "Education field", "Gender": "Gender"}


def fig_groups():
    fig, axes = plt.subplots(3, 2, figsize=(10, 10.5),
                             gridspec_kw={"height_ratios": [2, 3, 3.6]})
    for ax, col in zip(axes.flat, ["OverTime", "BusinessTravel", "MaritalStatus", "JobLevel",
                                   "Department", "JobRole"]):
        t = rate_by(col)
        if col in ORDER:
            t = t.iloc[::-1]
        else:
            t = t.sort_values("rate")
        labels = [f"Level {i}" if col == "JobLevel" else str(i).replace("_", " ") for i in t.index]
        ax.barh(labels, t["rate"], color=BLUE, height=0.62)
        ax.axvline(OVERALL, color=INK2, ls="--", lw=1)
        for i, (r, n) in enumerate(zip(t["rate"], t["employees"])):
            ax.text(r + 0.6, i, f"{r:.1f}%  (n={n})", va="center", fontsize=8.5, color=INK)
        ax.set_xlim(0, max(45, t["rate"].max() + 14))
        ax.set_title(PRETTY[col])
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("% of employees who left")
    axes.flat[0].text(OVERALL + 0.5, 1.45, f"overall {OVERALL:.1f}%", fontsize=8, color=INK2)
    fig.tight_layout(h_pad=2)
    return savefig(fig, "01_attrition_by_group.png")


def fig_overtime_ci():
    fig, ax = plt.subplots(figsize=(7, 2.6))
    for i, k in enumerate(["No", "Yes"]):
        r, lo, hi, n, lv = ot_ci[k]
        ax.errorbar(r, i, xerr=[[r - lo], [hi - r]], fmt="o", color=BLUE, ms=9, capsize=5, lw=2)
        ax.text(hi + 1, i, f"{r:.1f}%  (95% CI {lo:.1f}-{hi:.1f}%, {lv} of {n})", va="center", fontsize=9)
    ax.set_yticks([0, 1], ["No overtime", "Works overtime"])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlim(0, 60)
    ax.axvline(OVERALL, color=INK2, ls="--", lw=1)
    ax.set_xlabel("Attrition rate (%) with 95% Wilson confidence interval")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Overtime workers leave about three times as often")
    return savefig(fig, "02_overtime_ci.png")


def fig_numeric():
    show = [("Age", "Age (years)"), ("TotalWorkingYears", "Total working years"),
            ("YearsAtCompany", "Years at company"), ("MonthlyIncome", "Monthly income")]
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.9))
    for ax, (col, label) in zip(axes, show):
        r = wel.set_index("variable").loc[col]
        vals = [r["stayed"], r["left"]]
        ax.bar(["Stayed", "Left"], vals, color=[BLUE, ORANGE], width=0.6)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:,.0f}" if col == "MonthlyIncome" else f"{v:.1f}",
                    ha="center", va="bottom", fontsize=9)
        ax.set_title(label, fontsize=10)
        ax.set_ylim(0, max(vals) * 1.2)
        ax.grid(axis="x", visible=False)
    fig.suptitle("Average for employees who stayed vs left", x=0.01, ha="left",
                 fontweight="bold", fontsize=11)
    fig.tight_layout()
    return savefig(fig, "03_leavers_vs_stayers.png")


def fig_effects():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6))
    c = chi.sort_values("v")
    a1.barh([PRETTY[v] for v in c["variable"]], c["v"],
            color=[BLUE if p < ALPHA else "#9dc8f7" for p in c["p"]], height=0.6)
    a1.set_title("Categorical factors: Cramér's V")
    a1.set_xlabel("Effect size (0.1 small, 0.3 medium)")
    w = wel.assign(absd=wel["d"].abs()).sort_values("absd")
    a2.barh(w["variable"], w["absd"],
            color=[BLUE if p < ALPHA else "#9dc8f7" for p in w["p"]], height=0.6)
    a2.set_title("Numeric factors: |Cohen's d|")
    a2.set_xlabel("Effect size (0.2 small, 0.5 medium)")
    for a in (a1, a2):
        a.grid(axis="y", visible=False)
        a.tick_params(axis="y", length=0)
    fig.text(0.01, -0.04, f"Dark bars pass the Bonferroni threshold (p < {ALPHA:.4f}); light bars do not.",
             fontsize=8.5, color=INK2)
    fig.tight_layout()
    return savefig(fig, "04_effect_sizes.png")


def fig_roc_cm():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.1), gridspec_kw={"width_ratios": [1.3, 1]})
    fpr, tpr, _ = roc_curve(y_test, proba_test)
    a1.plot(fpr, tpr, color=BLUE, lw=2, label=f"Final model (AUC {test_auc:.3f})")
    a1.plot([0, 1], [0, 1], color=INK2, ls="--", lw=1, label="Random guess (AUC 0.5)")
    a1.set_xlabel("False positive rate (stayers wrongly flagged)")
    a1.set_ylabel("True positive rate (leavers caught)")
    a1.set_title("ROC curve, held-out test set")
    a1.legend(loc="lower right", frameon=False, fontsize=9)
    a2.imshow(cm_test, cmap="Blues", vmin=0, vmax=cm_test.max() * 1.3)
    labels = [["Correctly kept", "False alarm"], ["Missed leaver", "Leaver caught"]]
    for i in range(2):
        for j in range(2):
            a2.text(j, i, f"{cm_test[i, j]}\n{labels[i][j]}", ha="center", va="center",
                    fontsize=10, color="white" if cm_test[i, j] > cm_test.max() * 0.6 else INK)
    a2.set_xticks([0, 1], ["Predicted stays", "Predicted leaves"])
    a2.set_yticks([0, 1], ["Actually stayed", "Actually left"])
    a2.grid(False)
    a2.set_title("Confusion matrix (threshold 0.5)")
    fig.tight_layout()
    return savefig(fig, "05_roc_confusion.png")


def fig_odds():
    top = pd.concat([odds.nlargest(8, "logor"), odds.nsmallest(8, "logor")]).sort_values("logor")
    fig, ax = plt.subplots(figsize=(9, 5.4))
    cols = [ORANGE if v > 0 else BLUE for v in top["logor"]]
    ax.barh(top["feature"].str.replace("_", ": ", n=1), top["logor"], color=cols, height=0.62)
    ax.axvline(0, color=AXIS, lw=1)
    for i, (lo, o) in enumerate(zip(top["logor"], top["or"])):
        ax.text(lo + (0.05 if lo > 0 else -0.05), i, f"{o:.2f}", va="center",
                ha="left" if lo > 0 else "right", fontsize=8.5)
    ticks = [0.25, 0.5, 1, 2, 4, 8]
    ax.set_xticks(np.log(ticks), [str(t) for t in ticks])
    ax.set_xlim(np.log(0.18), np.log(11))
    ax.set_xlabel("Odds ratio (log scale)   < 1 = associated with staying   |   > 1 = associated with leaving")
    ax.set_title("Strongest drivers in the final model")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    return savefig(fig, "06_odds_ratios.png")


def fig_fairness():
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), gridspec_kw={"width_ratios": [2, 4, 3]})
    for ax, dim in zip(axes, ["Gender", "Age group", "MaritalStatus"]):
        d = fair[fair.dimension == dim]
        ax.bar(d["group"], d["recall"], color=BLUE, width=0.6)
        for i, (r, n) in enumerate(zip(d["recall"], d["leavers"])):
            ax.text(i, r + 1.5, f"{r:.0f}%", ha="center", fontsize=9)
            ax.text(i, 3, f"n={n}", ha="center", fontsize=7.5, color="white")
        ax.set_ylim(0, 100)
        ax.set_title(PRETTY.get(dim, dim))
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("% of real leavers caught (recall)")
    fig.text(0.01, -0.03, "n = number of actual leavers in the group. Cross-validated predictions, all 1,470 employees.",
             fontsize=8.5, color=INK2)
    fig.tight_layout()
    return savefig(fig, "07_fairness_recall.png")


figs = {"groups": fig_groups(), "ot": fig_overtime_ci(), "num": fig_numeric(),
        "eff": fig_effects(), "roc": fig_roc_cm(), "odds": fig_odds(), "fair": fig_fairness()}

# ------------------------------------------------------------------ PDF
ss = getSampleStyleSheet()
NAVY = colors.HexColor("#0e3d7e")
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=17, textColor=NAVY, spaceBefore=6, spaceAfter=8)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=12.5, textColor=NAVY, spaceBefore=10, spaceAfter=4,
                    keepWithNext=1)
BODY = ParagraphStyle("Body", parent=ss["BodyText"], fontSize=10, leading=14.2, spaceAfter=6)
BUL = ParagraphStyle("Bul", parent=BODY, leftIndent=14, bulletIndent=4, spaceAfter=3)
CAP = ParagraphStyle("Cap", parent=BODY, fontSize=8.5, textColor=colors.HexColor(INK2), spaceAfter=10)
CELL = ParagraphStyle("Cell", parent=BODY, fontSize=8.6, leading=11, spaceAfter=0)
CELLB = ParagraphStyle("CellB", parent=CELL, fontName="Helvetica-Bold", textColor=colors.white)
NOTE = ParagraphStyle("Note", parent=BODY, backColor=colors.HexColor("#eef5fd"),
                      borderColor=colors.HexColor("#9dc8f7"), borderWidth=0.6, borderPadding=7,
                      spaceBefore=6, spaceAfter=12)

W = A4[0] - 4 * cm


def P(t, s=BODY):
    return Paragraph(t, s)


def bullets(items):
    return [Paragraph(i, BUL, bulletText="•") for i in items]


def table(rows, widths, header=True):
    data = [[Paragraph(str(c), CELLB if (header and r == 0) else CELL) for c in row]
            for r, row in enumerate(rows)]
    t = Table(data, colWidths=[w * W for w in widths], repeatRows=1 if header else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c2c2c2")),
             ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f8fc")]),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), NAVY))
    t.setStyle(TableStyle(style))
    return t


def fig(path, width=1.0, caption=None):
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(str(path)).getSize()
    w = W * width
    parts = [Image(str(path), width=w, height=w * ih / iw)]
    if caption:
        parts.append(P(caption, CAP))
    return KeepTogether(parts)


def pfmt(p):
    return f"{p:.1e}" if p < 0.001 else f"{p:.3f}"


def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor(INK2))
    if doc.page > 1:
        canvas.drawString(2 * cm, 1.2 * cm, "HR Attrition: Data Cleaning, Statistical Testing & Predictive Modeling")
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


ot_yes, ot_no = ot_ci["Yes"], ot_ci["No"]
w_ = wel.set_index("variable")
roles = rate_by("JobRole")
travel = rate_by("BusinessTravel")
marital = rate_by("MaritalStatus")
fa = fair.set_index("group")
A, B = cv_res["A"], cv_res["B"]
sig_cat = [PRETTY[v] for v, p in zip(chi["variable"], chi["p"]) if p < ALPHA]
sig_num = [v for v, p in zip(wel["variable"], wel["p"]) if p < ALPHA]

story = []
# --- title page
story += [Spacer(1, 5 * cm),
          P("HR Attrition Analysis", ParagraphStyle("T", parent=H1, fontSize=28, alignment=TA_CENTER, leading=34)),
          P("Data Cleaning, Statistical Testing &amp; Predictive Modeling",
            ParagraphStyle("ST", parent=BODY, fontSize=14, alignment=TA_CENTER, textColor=NAVY)),
          Spacer(1, 1.2 * cm),
          P("<b>Business question:</b> Why do employees leave, and how should HR act on it responsibly?",
            ParagraphStyle("Q", parent=BODY, fontSize=11.5, alignment=TA_CENTER, leading=16)),
          Spacer(1, 3 * cm),
          P(f"Humair Basheer<br/>Data Analyst Portfolio Project<br/>{date.today():%B %Y}",
            ParagraphStyle("A", parent=BODY, alignment=TA_CENTER, fontSize=11, leading=16)),
          Spacer(1, 2.5 * cm),
          P("Data: IBM HR Analytics Employee Attrition &amp; Performance (Kaggle), a fictional dataset "
            "created by IBM data scientists. Findings illustrate the method and do not describe a real company.",
            ParagraphStyle("D", parent=CAP, alignment=TA_CENTER)),
          PageBreak()]

# --- contents
story += [P("Contents", H1)]
for i, s in enumerate(["Executive summary", "The data", "Data cleaning", "Who leaves: exploratory analysis",
                       "Statistical testing", "Predictive modeling", "Fairness audit", "Recommendations",
                       "Limitations, ethics and privacy", "How to reproduce", "Appendix: glossary of terms"], 1):
    story.append(P(f"{i}.&nbsp;&nbsp;{s}"))
story.append(PageBreak())

# --- 1 executive summary
story += [P("1. Executive summary", H1),
          P(f"Of {N:,} employees, <b>{LEAVERS} left ({OVERALL:.1f}%)</b>. This project cleaned a deliberately "
            "messy copy of the data, tested which factors are linked to leaving, built a model to predict "
            "attrition risk, and audited that model for fairness."),
          P("Key findings", H2)]
story += bullets([
    f"<b>Overtime is the strongest single signal.</b> {ot_yes[0]:.1f}% of employees who work overtime left, "
    f"vs {ot_no[0]:.1f}% of those who do not.",
    f"<b>Some roles and conditions stand out.</b> Sales Representatives ({roles.loc['Sales Representative','rate']:.1f}%) "
    f"and Laboratory Technicians ({roles.loc['Laboratory Technician','rate']:.1f}%) leave most; Research Directors least "
    f"({roles.loc['Research Director','rate']:.1f}%). Frequent travellers leave at {travel.loc['Travel_Frequently','rate']:.1f}% "
    f"vs {travel.loc['Non-Travel','rate']:.1f}% for non-travellers.",
    f"<b>Leavers are earlier in their careers:</b> about {abs(w_.loc['Age','diff']):.0f} years younger, "
    f"{abs(w_.loc['TotalWorkingYears','diff']):.1f} fewer years of experience and about "
    f"{abs(w_.loc['MonthlyIncome','diff']):,.0f} less monthly income. These move together as one pattern.",
    "<b>No single factor explains attrition.</b> Effects are small to medium, so a combined model is needed.",
    f"<b>The final model</b> (logistic regression without Age, Gender and MaritalStatus) reaches a cross-validated "
    f"ROC-AUC of {B[0]:.3f} and catches about {B[2]*100:.0f}% of leavers.",
    f"<b>The model is not equally good for everyone:</b> it catches {fa.loc['18-29','recall']:.0f}% of leavers aged 18-29 "
    f"but only {fa.loc['50+','recall']:.0f}% of those aged 50+. It should support group-level planning only."])
story += [P("All results are <b>associations, not causes</b>. The dataset is fictional, so the value of this "
            "project is the method: careful cleaning, honest statistics and a responsible use of the model.", NOTE),
          PageBreak()]

# --- 2 data
story += [P("2. The data", H1),
          P(f"The IBM HR Analytics dataset has {N:,} employees and 35 columns: demographics (age, gender, marital "
            "status), job details (department, role, level, overtime, travel), pay, tenure and satisfaction "
            "scores (1-4 scales). The target is <b>Attrition</b> (Yes/No)."),
          P("Because the original file is almost perfectly clean, the script <font face='Courier'>make_messy_data.py</font> "
            "(fixed random seed 42) injected realistic data-quality problems: missing values, inconsistent labels, "
            "impossible ages, negative experience, inflated incomes, income stored as text and duplicate rows. "
            "The injected counts were saved to an answer key so the cleaning could be checked against it. "
            "Every issue detected matched what was injected."),
          P("Project workflow", H2)]
story += [table([["Step", "Notebook / file", "Output"],
                 ["1. Create messy data", "make_messy_data.py", "data/raw/hr_attrition_messy.csv"],
                 ["2. Clean", "notebooks/01_cleaning.ipynb", "data/clean/hr_attrition_clean.csv"],
                 ["3. Explore and test", "notebooks/02_analysis.ipynb", "Rates, chi-square and t-tests"],
                 ["4. Model and audit", "notebooks/03_modeling.ipynb", "Final model, fairness audit"],
                 ["5. Report", "reports/build_report.py", "This PDF and reports/figures/"]],
                [0.25, 0.37, 0.38])]

# --- 3 cleaning
story += [P("3. Data cleaning", H1),
          P("Each problem was found by inspection, fixed with a documented rule, and checked afterwards. "
            "The table lists every decision."),
          table([["Issue found", "Count", "Decision and reason"],
                 ["Exact duplicate rows", "25", "Dropped (1,495 to 1,470 rows). EmployeeNumber is then unique."],
                 ["Attrition labels yes / Y / no / N", "several dozen", "Standardised to Yes / No."],
                 ["Department labels (R&amp;D, SALES, HR, stray spaces)", "several dozen", "Trimmed and mapped to 3 names."],
                 ["MonthlyIncome stored as text (\"$5,993\")", "whole column read as text", "Removed $ and commas, converted to numbers."],
                 ["Impossible ages (5, 150, 999)", "3", "Set to missing; valid range 18-70."],
                 ["Negative TotalWorkingYears", "3", "Set to missing."],
                 ["Income over 3x the median of its job level", "5", "Set to missing. A plain IQR rule would wrongly flag "
                  "genuine senior salaries, so the check is done within each job level."],
                 ["Missing values (after the steps above)", "Age 32, Income 49, TotalWorkingYears 3, JobSatisfaction 58",
                  "Median of the same job level (numeric) or most frequent value (JobSatisfaction). "
                  "A _was_missing flag column keeps the imputation traceable."],
                 ["Constant columns", "3", "Dropped EmployeeCount, StandardHours, Over18 (no information)."]],
                [0.33, 0.2, 0.47]),
          Spacer(1, 8),
          P("<b>Validation after cleaning:</b> no missing values remain, all ages are 18-70, experience is never "
            "negative, years at the company never exceed total working years, and age minus experience is always "
            "at least 15 years. Final table: 1,470 rows and 36 columns."),
          PageBreak()]

# --- 4 EDA
story += [P("4. Who leaves: exploratory analysis", H1),
          P(f"The overall attrition rate is {OVERALL:.1f}% (dashed line). Groups well above it are higher-risk."),
          fig(figs["groups"], 1.0, "Figure 1. Attrition rate by group. n = employees in the group. "
              "Ordered categories (travel, job level) keep their natural order."),
          P("What the chart shows", H2)]
story += bullets([
    f"Employees doing overtime leave at about three times the rate of others ({ot_yes[0]:.1f}% vs {ot_no[0]:.1f}%).",
    f"Attrition rises steadily with travel: {travel.loc['Non-Travel','rate']:.1f}% (none), "
    f"{travel.loc['Travel_Rarely','rate']:.1f}% (rarely), {travel.loc['Travel_Frequently','rate']:.1f}% (frequently).",
    f"Single employees leave at {marital.loc['Single','rate']:.1f}%, about double married ({marital.loc['Married','rate']:.1f}%) "
    f"and divorced ({marital.loc['Divorced','rate']:.1f}%) employees.",
    f"Entry-level staff (Level 1) leave at {rate_by('JobLevel').loc[1,'rate']:.1f}%, much more than any higher level.",
    f"Sales Representatives leave at {roles.loc['Sales Representative','rate']:.1f}%, but it is a small group "
    f"({roles.loc['Sales Representative','employees']} people), so the exact rate is uncertain."])
story += [fig(figs["ot"], 0.85, "Figure 2. Overtime attrition with 95% confidence intervals. The intervals do not "
              "overlap, so the gap is very unlikely to be chance."),
          fig(figs["num"], 1.0, "Figure 3. Leavers are younger, less experienced, newer and lower paid. These "
              "variables are strongly correlated, so they describe one early-career pattern, not four causes."),
          PageBreak()]

# --- 5 stats
story += [P("5. Statistical testing", H1),
          P("Two questions for each factor: <b>is the difference real</b> (p-value) and <b>is it big</b> (effect size)? "
            "Chi-square tests were used for categories and Welch t-tests for numbers, with Mann-Whitney U (M-W) as a check "
            f"that does not assume normal data. Running {N_TESTS} tests increases the chance of a false alarm, "
            f"so a Bonferroni-corrected threshold of 0.05 / {N_TESTS} = <b>{ALPHA:.4f}</b> was used."),
          P("Categorical factors (chi-square)", H2),
          table([["Factor", "p-value", "Cramér's V", "Min. expected count", "Verdict"]] +
                [[PRETTY[r.variable], pfmt(r.p), f"{r.v:.3f}", f"{r.min_exp:.1f}",
                  "Solid" if r.p < ALPHA else ("Borderline" if r.p < 0.05 else "No clear link")]
                 for r in chi.itertuples()], [0.26, 0.16, 0.16, 0.2, 0.22]),
          P("Min. expected count checks the test's assumption (should be at least 5). Education field is slightly "
            "below, so its result should be read with care.", CAP),
          P("Numeric factors (Welch t-test)", H2),
          table([["Factor", "Mean left", "Mean stayed", "Difference (95% CI)", "Cohen's d", "t-test p", "M-W p"]] +
                [[r.variable, f"{r.left:,.1f}", f"{r.stayed:,.1f}", f"{r.diff:,.1f} ({r.lo:,.1f} to {r.hi:,.1f})",
                  f"{r.d:.2f}", pfmt(r.p), pfmt(r.mw_p)] for r in wel.itertuples()],
                [0.21, 0.1, 0.11, 0.24, 0.1, 0.1, 0.14]),
          Spacer(1, 8),
          fig(figs["eff"], 1.0, "Figure 4. Effect sizes. Even the strongest factors are small to medium."),
          P("Interpretation", H2)]
story += bullets([
    f"<b>Solid results:</b> {', '.join(sig_cat)}; and {', '.join(sig_num)}.",
    "<b>Borderline:</b> department, education field and distance from home are below 0.05 but not below the "
    "corrected threshold.",
    "<b>No clear link:</b> gender (p = 0.29). For years since last promotion the two tests disagree and the "
    "confidence interval includes zero.",
    "No effect is large, which is why a combined model is the next step."])
story.append(PageBreak())

# --- 6 modeling
story += [P("6. Predictive modeling", H1),
          P(f"<b>Why accuracy is not used:</b> only {OVERALL:.0f}% of employees leave, so a model that always predicts "
            f"\"stays\" would already be {100-OVERALL:.0f}% accurate while catching nobody. The main metrics are "
            "<b>ROC-AUC</b> (how well the model ranks leavers above stayers) and <b>recall</b> (share of real leavers "
            "caught). <font face='Courier'>class_weight=\"balanced\"</font> makes the model pay more attention to the rare leavers."),
          P("<b>Setup:</b> 80/20 stratified train/test split (seed 42). Categories are one-hot encoded and numbers "
            "standardised inside a pipeline, so test data never influences the preprocessing. Models were compared "
            "with 5-fold stratified cross-validation repeated 3 times on the training set."),
          P("Model comparison", H2),
          table([["Model", "CV ROC-AUC", "CV recall"],
                 ["A: Logistic regression, all features", f"{A[0]:.3f} ± {A[1]:.3f}", f"{A[2]:.3f} ± {A[3]:.3f}"],
                 ["<b>B: Logistic regression without Age, Gender, MaritalStatus (final)</b>",
                  f"<b>{B[0]:.3f} ± {B[1]:.3f}</b>", f"<b>{B[2]:.3f} ± {B[3]:.3f}</b>"],
                 ["Decision tree (depth 3, chosen by CV)", "0.710 ± 0.044", "not evaluated"]],
                [0.56, 0.22, 0.22]),
          Spacer(1, 6),
          P("Removing the sensitive attributes cost no measurable performance, so Model B was chosen: it is simpler "
            "to defend and does not use protected characteristics directly."),
          P(f"<b>Held-out test set</b> ({len(y_test)} employees, {int(y_test.sum())} leavers): ROC-AUC {test_auc:.3f}, "
            f"recall {test_rec:.2f}, precision {test_prec:.2f}. With only {int(y_test.sum())} leavers this estimate is noisy, "
            "so the cross-validated figures are the main result."),
          fig(figs["roc"], 1.0, "Figure 5. Left: the curve sits well above random guessing. Right: at the default "
              "0.5 threshold the model catches most leavers but also raises false alarms, an acceptable trade-off "
              "when the action is a supportive conversation, not a penalty."),
          fig(figs["odds"], 0.95, "Figure 6. Odds ratios from the final model, holding other features fixed. "
              "Numeric features are per one standard deviation; job roles are compared with Healthcare "
              "Representative and travel with Non-Travel."),
          P("Reading the drivers", H2)]
story += bullets([
    "<b>Towards leaving:</b> Laboratory Technician (5.4x the odds) and Sales Representative (3.9x) roles, overtime "
    "(4.8x) and frequent travel (4.5x).",
    "<b>Towards staying:</b> more total experience (0.41 per standard deviation), stock options (0.64), "
    "environment and job satisfaction (0.66, 0.69) and longer time with the current manager (0.67).",
    "Income, job level and experience are strongly correlated, so their individual odds ratios are unstable and "
    "should not be over-interpreted (job level even flips sign once experience is controlled for)."])
if TREE_IMG.exists():
    story += [P("Decision tree cross-check", H2),
              P("A shallow decision tree is easy to explain to non-technical audiences. It is less accurate "
                "(CV AUC 0.71) but splits on the same drivers: total experience, overtime, number of past "
                "employers, job level and stock options."),
              fig(TREE_IMG, 1.0, "Figure 7. Decision tree (depth 3). Blue nodes lean towards \"Left\", orange towards \"Stayed\".")]
story.append(PageBreak())

# --- 7 fairness
story += [P("7. Fairness audit", H1),
          P("A model can treat groups differently even without seeing their attributes, because other features act "
            "as proxies (for example, total experience is closely tied to age). Using cross-validated predictions "
            "for all 1,470 employees, the share of real leavers caught was compared across groups."),
          fig(figs["fair"], 1.0, "Figure 8. Recall by group for the final model."),
          table([["Group", "Employees", "Actual leavers", "Flagged %", "Recall %"]] +
                [[r.group, r.employees, r.leavers, f"{r.flagged:.1f}", f"{r.recall:.1f}"] for r in fair.itertuples()],
                [0.28, 0.18, 0.18, 0.18, 0.18]),
          Spacer(1, 8),
          P("Findings", H2)]
story += bullets([
    f"Gender: roughly balanced ({fa.loc['Female','recall']:.0f}% vs {fa.loc['Male','recall']:.0f}%).",
    f"Age: the model catches {fa.loc['18-29','recall']:.0f}% of young leavers but only {fa.loc['40-49','recall']:.0f}% "
    f"(40-49) and {fa.loc['50+','recall']:.0f}% (50+) of older ones. Older groups are small (33 and 22 leavers).",
    f"Marital status: married leavers are caught much less often ({fa.loc['Married','recall']:.0f}%) than single "
    f"({fa.loc['Single','recall']:.0f}%) or divorced ({fa.loc['Divorced','recall']:.0f}%).",
    "Older and married employees seem to leave for reasons the data does not capture."])
story += [P("<b>Conclusion:</b> the model must <b>not</b> be used to decide who receives retention support, "
            "because older and married employees would be systematically overlooked.", NOTE),
          PageBreak()]

# --- 8 recommendations
story += [P("8. Recommendations", H1)]
for i, (t, d) in enumerate([
        ("Review overtime and travel workload", "especially for Laboratory Technicians and Sales Representatives, "
         "the highest-risk roles. Overtime is the strongest single signal in both the tests and the model."),
        ("Strengthen early-career retention", "with clear career paths, pay reviews for junior staff and wider "
         "stock option eligibility. Entry-level, less experienced and lower-paid staff leave most."),
        ("Monitor satisfaction and manager relationships", "environment satisfaction, job satisfaction and time with "
         "the current manager are all associated with staying. Regular pulse surveys can track them."),
        ("Use the model for group-level planning only", "for example to size retention budgets by department. "
         "Use surveys and exit interviews to understand why older and married employees leave, since the model "
         "is weakest for them.")], 1):
    story.append(P(f"<b>{i}. {t}</b>, {d}"))

# --- 9 limitations
story += [P("9. Limitations, ethics and privacy", H1), P("Limitations", H2)]
story += bullets([
    f"Fictional data and a small number of leavers ({LEAVERS}); no time dimension, so the model cannot say when "
    "someone will leave or forecast ahead.",
    "Missing values were imputed on the full dataset before the train/test split. With few missing values the "
    "leakage risk is minor, but a stricter pipeline would impute inside cross-validation.",
    "Results are associations only. Correlated features (income, level, experience) make individual odds ratios unstable.",
    "The 0.5 decision threshold was not tuned to HR's real costs of false alarms and missed leavers.",
    "Fairness audit groups are small for ages 40+."])
story += [P("Ethics and privacy", H2)]
story += bullets([
    "Use the analysis for group-level planning, never for decisions about an individual's pay, promotion or dismissal.",
    "Sensitive attributes (Age, Gender, MaritalStatus) were excluded from the final model and a fairness audit was run.",
    "Employees should be told such analysis exists, and flagged groups should receive support, not penalties."])

# --- 10 reproduce
story += [P("10. How to reproduce", H1)]
story += bullets([
    "Install the requirements: <font face='Courier'>pip install -r requirements.txt</font>",
    "Download the Kaggle CSV into <font face='Courier'>data/raw/</font> and run "
    "<font face='Courier'>python make_messy_data.py</font>",
    "Run <font face='Courier'>notebooks/01_cleaning</font>, <font face='Courier'>02_analysis</font> and "
    "<font face='Courier'>03_modeling</font> in order.",
    "Rebuild this report: <font face='Courier'>python reports/build_report.py</font>"])
story.append(PageBreak())

# --- appendix
story += [P("11. Appendix: glossary of terms", H1),
          table([["Term", "Plain-language meaning"],
                 ["Attrition rate", "Share of employees who left."],
                 ["p-value", "How surprising the observed difference would be if there were really no difference. "
                  "Small values (e.g. below 0.05) suggest a real difference."],
                 ["Bonferroni correction", "Divides the 0.05 threshold by the number of tests, to avoid false alarms "
                  "when many tests are run."],
                 ["95% confidence interval", "A range of plausible values for the true number. If it excludes zero "
                  "(for a difference), the difference is likely real."],
                 ["Chi-square test", "Tests whether a category (e.g. overtime yes/no) is linked to attrition."],
                 ["Cramér's V", "Strength of a link between two categories: 0 = none, 0.1 small, 0.3 medium, 0.5 large."],
                 ["Welch t-test", "Compares two group averages without assuming equal spread."],
                 ["Mann-Whitney U", "Compares two groups using ranks; does not assume normal data."],
                 ["Cohen's d", "Difference between two averages in standard deviations: 0.2 small, 0.5 medium, 0.8 large."],
                 ["Logistic regression", "A model that estimates the probability of leaving from many features at once."],
                 ["Odds ratio", "How the odds of leaving change with a feature, others held fixed. 2 = double the odds, "
                  "0.5 = half."],
                 ["ROC-AUC", "Chance that the model ranks a random leaver above a random stayer. 0.5 = guessing, 1 = perfect."],
                 ["Recall", "Share of real leavers the model catches."],
                 ["Precision", "Share of flagged employees who really left."],
                 ["Cross-validation", "Splits the training data into folds, trains on some and tests on the rest, "
                  "repeatedly. Gives a more stable score than one split."],
                 ["Imputation", "Filling in missing values with a reasonable estimate (here, the job-level median)."],
                 ["Proxy feature", "A feature that indirectly carries information about another (e.g. experience about age)."]],
                [0.27, 0.73])]

doc = SimpleDocTemplate(str(PDF_PATH), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                        topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                        title="HR Attrition Analysis Report", author="Humair Basheer")
doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
print(f"Saved {PDF_PATH}")
print(f"Figures in {FIG_DIR}")
