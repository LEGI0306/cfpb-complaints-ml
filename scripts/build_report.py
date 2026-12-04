"""Builds report/MLDA.CW1.18223_Report.docx from the notebook's figures and metrics.

Formatting follows the coursework brief: Times New Roman 12, single spacing, A4, ID number on every page,
no student name, table of contents, numbered pages, Harvard referencing.
After building, open the file in Word and update fields (F9) - or run scripts/update_toc.ps1.
"""
import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figures"
OUT = ROOT / "report" / "MLDA.CW1.18223_Report.docx"
STUDENT_ID = "00018223"
APP_URL = "https://cfpb-relief-predictor.streamlit.app"
REPO_URL = "https://github.com/LEGI0306/cfpb-complaints-ml"

M = json.loads((ROOT / "models" / "metrics.json").read_text())
TEST, VAL, BEST = M["test"], M["validation"], M["best"]
LOG = M["cleaning_log"]

doc = Document()

# ------------------------------------------------------------------ page & styles
for s in doc.sections:
    s.page_height, s.page_width = Cm(29.7), Cm(21.0)
    s.left_margin = s.right_margin = Cm(2.5)
    s.top_margin = s.bottom_margin = Cm(2.3)

normal = doc.styles["Normal"]
normal.font.name = "Times New Roman"
normal.font.size = Pt(12)
normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
normal.paragraph_format.line_spacing = 1.0
normal.paragraph_format.space_after = Pt(6)

for lvl, size in [(1, 16), (2, 13), (3, 12)]:
    st = doc.styles[f"Heading {lvl}"]
    st.font.name = "Times New Roman"
    st.element.rPr.rFonts.set(qn("w:asciiTheme"), "")  # drop theme font so TNR is used
    rf = st.element.rPr.rFonts
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(a), "Times New Roman")
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rf.get(qn(a)) is not None:
            del rf.attrib[qn(a)]
    st.font.size = Pt(size)
    st.font.bold = True
    st.font.italic = False
    st.font.color.rgb = RGBColor(0, 0, 0)
    st.paragraph_format.space_before = Pt(12 if lvl == 1 else 8)
    st.paragraph_format.space_after = Pt(6)
    st.paragraph_format.keep_with_next = True

cap = doc.styles["Caption"]
cap.font.name = "Times New Roman"
cap.font.size = Pt(10)
cap.font.italic = True
cap.font.bold = False
cap.font.color.rgb = RGBColor(0x33, 0x33, 0x33)


# ------------------------------------------------------------------ helpers
def field(paragraph, instr: str, placeholder: str = ""):
    """Insert a complex field (PAGE, TOC, ...) into a paragraph."""
    run = paragraph.add_run()
    for tag, attr in [("w:fldChar", "begin"), ("w:instrText", instr), ("w:fldChar", "separate")]:
        el = OxmlElement(tag)
        if tag == "w:fldChar":
            el.set(qn("w:fldCharType"), attr)
        else:
            el.set(qn("xml:space"), "preserve")
            el.text = attr
        run._r.append(el)
    paragraph.add_run(placeholder)
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    paragraph.add_run()._r.append(end)


def p(text: str = "", bold_lead: str | None = None, align=WD_ALIGN_PARAGRAPH.JUSTIFY, style=None):
    para = doc.add_paragraph(style=style)
    para.alignment = align
    if bold_lead:
        para.add_run(bold_lead).bold = True
    _add_inline(para, text)
    return para


def _add_inline(para, text):
    """Very small markup: **bold** and *italic*."""
    import re
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text):
        if part.startswith("**"):
            para.add_run(part[2:-2]).bold = True
        elif part.startswith("*") and part.endswith("*") and len(part) > 1:
            para.add_run(part[1:-1]).italic = True
        elif part:
            para.add_run(part)


def bullets(items):
    for it in items:
        para = doc.add_paragraph(style="List Bullet")
        para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        para.paragraph_format.space_after = Pt(2)
        _add_inline(para, it)


fig_no = [0]
tab_no = [0]


def figure(name: str, caption: str, width_cm: float = 15.5):
    fig_no[0] += 1
    doc.add_picture(str(FIG / f"{name}.png"), width=Cm(width_cm))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.paragraphs[-1].paragraph_format.keep_with_next = True
    c = doc.add_paragraph(f"Figure {fig_no[0]}. {caption}", style="Caption")
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    return fig_no[0]


def table(df: pd.DataFrame, caption: str, widths=None, font=10, index=True):
    tab_no[0] += 1
    c = doc.add_paragraph(f"Table {tab_no[0]}. {caption}", style="Caption")
    c.paragraph_format.keep_with_next = True
    data = df.reset_index() if index else df
    t = doc.add_table(rows=1, cols=len(data.columns))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, col in enumerate(data.columns):
        cell = t.rows[0].cells[i]
        cell.text = ""
        r = cell.paragraphs[0].add_run(str(col))
        r.bold = True
        r.font.size = Pt(font)
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"), "D9E2F3")
        cell._tc.get_or_add_tcPr().append(shd)
    for _, row in data.iterrows():
        cells = t.add_row().cells
        for i, v in enumerate(row):
            txt = f"{v:.3f}" if isinstance(v, float) else str(v)
            cells[i].text = ""
            cells[i].paragraphs[0].add_run(txt).font.size = Pt(font)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    # keep each table on one page: rows cannot split, every row stays with the next one
    for ri, row in enumerate(t.rows):
        trPr = row._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if ri == 0:
            trPr.append(OxmlElement("w:tblHeader"))
        if ri < len(t.rows) - 1:
            for cell in row.cells:
                for para in cell.paragraphs:
                    para.paragraph_format.keep_with_next = True
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return tab_no[0]


def page_break():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


# ------------------------------------------------------------------ header / footer (every page)
sec = doc.sections[0]
hp = sec.header.paragraphs[0]
hp.text = f"Student ID: {STUDENT_ID}"
hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
hp.runs[0].font.size = Pt(10)
fp = sec.footer.paragraphs[0]
fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
fp.add_run("Page ").font.size = Pt(10)
field(fp, "PAGE", "1")
fp.add_run(" of ").font.size = Pt(10)
field(fp, "NUMPAGES", "1")

# ------------------------------------------------------------------ cover page
for _ in range(3):
    doc.add_paragraph()
for text, size, bold in [
    ("Westminster International University in Tashkent", 16, True),
    ("", 12, False),
    ("6COSC017C – Machine Learning and Data Analytics", 15, True),
    ("Coursework 1 (50%)", 13, False),
    ("", 12, False),
    ("Predicting Monetary Relief in US Consumer-Finance Complaints:", 18, True),
    ("An End-to-End Machine Learning Study of the CFPB Complaint Database (2025)", 14, False),
    ("", 12, False), ("", 12, False),
    (f"Student ID: {STUDENT_ID}", 14, True),
    ("Marker: Ruslan Isaev", 13, False),
    ("Submission deadline: 4 December 2026", 12, False),
    ("", 12, False),
    ("Live application: https://cfpb-relief-predictor.streamlit.app", 11, False),
    ("Repository: https://github.com/LEGI0306/cfpb-complaints-ml", 11, False),
]:
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = para.add_run(text)
    r.font.size = Pt(size)
    r.bold = bold
page_break()

# ------------------------------------------------------------------ TOC
h = doc.add_paragraph("Table of Contents")
h.runs[0].bold = True
h.runs[0].font.size = Pt(16)
toc = doc.add_paragraph()
field(toc, 'TOC \\o "1-3" \\h \\z \\u', "Right-click and choose 'Update Field' to build the table of contents.")
page_break()

# =================================================================== 1 INTRODUCTION
doc.add_heading("1. Introduction", 1)
doc.add_heading("1.1 Business case", 2)
p("The Consumer Financial Protection Bureau (CFPB) is the US federal agency that receives consumer complaints about "
  "financial products and forwards them to the companies concerned. Each company must respond, and the CFPB records "
  "how the complaint was closed: with an explanation, with non-monetary relief (for example a corrected credit "
  "record), or **with monetary relief** – a refund, reversed fee or other payment to the consumer (CFPB, 2026a). "
  "Monetary relief is the clearest observable evidence that a consumer suffered a financial loss that the company "
  "accepted responsibility for.")
p("In 2025 the CFPB forwarded more than 325,000 complaints about six everyday products (credit cards, bank accounts, "
  "money-transfer apps, mortgages, vehicle loans and student loans), yet only about 7% ended with monetary relief. "
  "Complaint-handling teams, consumer-protection supervisors and consumer advocates all face the same practical "
  "problem: *which of the thousands of incoming complaints are most likely to involve real, compensable harm?* A "
  "model that scores each complaint at intake can support three decisions:")
bullets([
    "**Triage** – route high-scoring complaints to experienced staff first, reducing the time harmed consumers wait.",
    "**Supervision** – aggregate scores by company or product to spot where harm is concentrated, before it shows "
    "up in enforcement actions.",
    "**Consumer guidance** – tell consumers which complaint types historically lead to refunds.",
])
doc.add_heading("1.2 Problem framing and research questions", 2)
p("The task is framed as **supervised binary classification**: given only information available when a complaint "
  "is received and routed (product, issue, company, state, submission channel, timing, consumer tags and regional "
  "economic context), predict whether it will be closed with monetary relief (1) or not (0). Three questions guide "
  "the study:")
bullets([
    "**RQ1.** Which complaint characteristics are associated with monetary relief, and how strong are they?",
    "**RQ2.** Which algorithm best ranks complaints by their likelihood of relief, given a strongly imbalanced target?",
    "**RQ3.** Does external regional economic data (state unemployment and income) add predictive value?",
])
p("Regression or clustering would answer different questions (how much is paid – not published; which complaints are "
  "similar – no actionable label). Classification is chosen because the decision being supported (review first or "
  "not) is binary, and the label is recorded reliably for every closed complaint.")

doc.add_heading("1.3 Dataset origin and licensing", 2)
p("Two public sources are joined (Table 1). The CFPB database was downloaded as the official bulk export on 27 "
  "November 2026 and filtered to complaints received between 1 January and 31 December 2025 for six products. The "
  "credit-reporting product (about 4.8 million complaints, overwhelmingly closed 'with explanation') was excluded "
  "because its outcome is almost constant and its volume would dominate the analysis. State economic indicators were "
  "downloaded from FRED, the Federal Reserve Bank of St. Louis data service (Federal Reserve Bank of St. Louis, 2026).")
table(pd.DataFrame([
    ["CFPB Consumer Complaint Database", "files.consumerfinance.gov/ccdb/complaints.csv.zip",
     "325,538 complaints × 15 columns (2025, 6 products)", "Public domain (CC0)"],
    ["FRED {state}UR – BLS Local Area Unemployment Statistics", "fred.stlouisfed.org",
     "51 states × monthly unemployment rate", "US Government work (public domain)"],
    ["FRED {state}PCPI – BEA personal income", "fred.stlouisfed.org",
     "51 states × annual per-capita income", "US Government work (public domain)"],
], columns=["Source", "URL", "Content", "Licence"]), "Data sources used in the project.", widths=[4.2, 4.6, 4.2, 3], index=False)
p("The dataset is not hosted on Kaggle in this form: Kaggle copies of the CFPB data are older extracts used mainly "
  "for text classification of the product from the complaint narrative, whereas this study uses the 2025 release, "
  "excludes the narrative and predicts the company's response. The dataset topic and URL were registered in the "
  "module discussion forum on 27 November 2026.")

# =================================================================== 2 EDA
doc.add_heading("2. Exploratory Data Analysis", 1)
doc.add_heading("2.1 Summary of the EDA", 2)
p("The EDA had four goals, each tied to a later decision: (i) understand the **target** and its imbalance (→ metric "
  "choice); (ii) describe **types, missingness and distributions** (→ cleaning, imputation and scaling); (iii) measure "
  "**associations** between features and the target (→ feature selection and algorithm choice); and (iv) detect "
  "**structure over time and across companies** (→ the splitting strategy and engineered features). The main findings "
  "were a 7.2% positive rate, very strong differences between products and companies, weak linear correlations for "
  "numeric variables, and a one-off surge of complaints in January 2025.")

doc.add_heading("2.2 Shape, data types and missing values", 2)
p(f"The raw extract has **{LOG['rows_in']:,} rows and 15 columns**. All fields arrive as text: two are timestamps "
  "(date received, date sent to company), one is an identifier, and the rest are categorical, several with high "
  "cardinality (1,850 companies, 160 sub-issues, 51 issues, 61 state codes). Missing values are concentrated in "
  "three fields: *Tags* (86.5% – empty means the consumer is neither a servicemember nor an older American), "
  "*Company public response* (66.4%) and *Sub-issue* (26.1%), plus 0.8% of rows without a state. Understanding "
  "*why* values are missing matters more than the percentage: an empty sub-issue means the issue has no sub-category "
  "on the CFPB form, so the absence is informative and should be encoded rather than imputed.")

doc.add_heading("2.3 Target variable", 2)
figure("01_target_distribution", "Distribution of the company's response to the consumer (all 2025 complaints).", 13)
p("Of the resolved complaints, 23,287 (7.2%) ended with monetary relief. This imbalance is the most consequential "
  "EDA finding: a classifier that always predicts 'no relief' would be 92.8% accurate while being useless, so "
  "accuracy is rejected as a metric (Section 4.4) and imbalance must be handled in training. 'In progress' (189) and "
  "'Untimely response' (3,704) complaints have no final outcome and are removed.")

doc.add_heading("2.4 Measures of central tendency and dispersion", 2)
summary = pd.DataFrame({
    "Mean": [1.446, 3.736, 4.269, 77.445, 0.089, 0.059, 0.175, 0.072],
    "Median": [0.0, 3.401, 4.2, 75.37, 0, 0, 0, 0],
    "Variance": [48.310, 5.281, 0.499, 116.248, 0.081, 0.056, 0.144, 0.067],
    "Std. dev.": [6.951, 2.298, 0.706, 10.782, 0.284, 0.236, 0.380, 0.259],
    "Min": [0, 0.693, 2.0, 54.433, 0, 0, 0, 0],
    "Max": [60, 9.454, 6.7, 119.772, 1, 1, 1, 1],
}, index=["days_to_send", "company_day_log_volume", "unemployment_rate (%)", "per_capita_income ($k)",
          "is_servicemember", "is_older_american", "zip_masked", "monetary_relief (target)"])
summary.index.name = "Variable"
table(summary, "Summary statistics of numeric and binary variables after cleaning (n = 321,645).",
      widths=[5, 1.8, 1.8, 1.9, 1.9, 1.6, 1.6])
p("The statistics reveal two very different kinds of variable. *days_to_send* has mean 1.45 days but median 0 and a "
  "standard deviation of 6.95 – a strongly right-skewed distribution in which most complaints are forwarded the same "
  "day and a few wait weeks. Such skew motivates capping the variable and preferring tree models, which are "
  "insensitive to monotone transformations. The economic variables, in contrast, are almost symmetric (mean ≈ median) "
  "with low dispersion, which already suggests limited discriminative power. The mean of a binary variable is its "
  "prevalence: 8.9% of complaints come from servicemembers and 5.9% from older Americans.")

doc.add_heading("2.5 Relationships with the target", 2)
figure("02_rate_by_product", "Monetary-relief rate by product; dashed line = overall rate.", 14)
p("Relief rates differ by a factor of thirty between products: 12.7% for credit cards and 10.6% for checking/savings "
  "accounts, but 0.4% for student loans and 1.7% for mortgages. Card and account disputes typically concern a specific "
  "charge or fee that can be refunded; mortgage and student-loan complaints concern servicing processes where the "
  "remedy is usually non-monetary. Product is therefore a key predictor; Section 4.7 checks that the models also rank "
  "complaints *within* each product, so they do not simply learn product prevalence.")
figure("05_companies", "Complaint volume against relief rate for the 15 most-complained-about companies.", 14)
p("Companies of similar size behave very differently: Bank of America and Citibank closed roughly 33% and 27% of "
  "complaints with monetary relief, while Block, Inc. (Cash App) and Early Warning Services (Zelle) – the two largest "
  "recipients – almost never did. Company is the single most associated variable (Section 2.7). This is a "
  "double-edged finding: it is predictive, but it means the model partly learns each company's *complaint-handling "
  "policy* rather than the merit of a complaint – an ethical point returned to in Section 5.4.")

doc.add_heading("2.6 Distributions and outliers", 2)
figure("06_numeric_distributions", "Histograms (top) and box plots by outcome (bottom) of the main numeric variables.")
p("Histograms were used to inspect shape and box plots to compare the two classes. The send-lag histogram confirms the "
  "long tail (891 complaints waited more than 60 days), justifying the cap at 60 days. Mann-Whitney U tests – chosen "
  "because the variables are not normally distributed – show that complaints with relief come from slightly higher-"
  "income states (median $78.3k vs $75.4k) and arrive on days with fewer complaints against the same company "
  "(p < 0.001), whereas send lag does not differ (p = 0.16). With 321,645 observations, even tiny differences are "
  "statistically significant, so effect sizes, not p-values, decide which features matter.")

doc.add_heading("2.7 Correlation analysis", 2)
figure("07_correlation_matrix", "Spearman correlation matrix of numeric features and the target.", 13.5)
p("Spearman's rank correlation was chosen over Pearson's because several variables are skewed or binary and the "
  "relationships need not be linear. No pair of predictors is highly collinear (the largest absolute coefficient is "
  "0.47, between same-day company volume and having a sub-issue), so no variable needs to be dropped for "
  "multicollinearity – relevant for the stability of logistic-regression coefficients. Correlations with the target are "
  "all weak (|ρ| ≤ 0.11). This does not mean the target is unpredictable: most of the signal is carried by categorical "
  "variables, which a correlation matrix cannot show. Cramér's V (Cramér, 1946), based on the chi-square test of "
  "independence, was therefore computed for the categorical variables (Figure 7).")
figure("08_cramers_v", "Association (Cramér's V) between categorical features and the target.", 12)
p("Company (V = 0.37), sub-issue (0.33) and issue (0.31) are moderately associated with relief, product and sub-product "
  "less so (0.19–0.20), and state, region and channel only weakly (< 0.08). All are significant at p < 0.001. This "
  "ranking justifies keeping the detailed issue/sub-issue fields despite their cardinality and anticipates that "
  "algorithms able to model interactions between company and issue (tree ensembles) should do well.")

doc.add_heading("2.8 Time structure – the January 2025 surge", 2)
figure("04_monthly_volume_rate", "Monthly complaint volume (bars) and relief rate (line) in 2025.", 14)
p("January 2025 contains 83,539 complaints – four times a normal month – concentrated between 15 and 20 January and "
  "directed mainly at Block, Inc. (31,078) and Early Warning Services (16,721); only 2.7% of January complaints ended "
  "in relief. The timing coincides with the CFPB order of 16 January 2025 requiring Block to pay up to $175 million over "
  "Cash App fraud handling (CFPB, 2025) and with the CFPB lawsuit against Early Warning Services and three banks over "
  "Zelle fraud filed in December 2024 (CFPB, 2024). The relief rate then rises steadily from 7% to 10% by December. "
  "Two design decisions follow directly: a **chronological split** (a random split would spread this episode across "
  "training and test data and overstate performance), and a feature measuring **same-day complaint volume against the "
  "company**, which lets the model recognise mass-complaint bursts.")

doc.add_heading("2.9 State-level economic data", 2)
figure("09_state_economics", "State relief rate against unemployment rate and per-capita income (bubble size = complaints).")
p("Aggregated to the 51 states, the relief rate has only a weak relationship with unemployment and income. This "
  "already suggests that the joined economic variables (RQ3) will add little once company and issue are known – a "
  "hypothesis tested formally by ablation in Section 4.7.")

# =================================================================== 3 DATA PREPARATION
doc.add_heading("3. Dataset Preparation", 1)
doc.add_heading("3.1 Summary of data preparation", 2)
p(f"Preparation turned {LOG['rows_in']:,} raw rows into a modelling table of {LOG['rows_out']:,} complaints and 20 "
  "features (8 categorical, 12 numeric), joined with two external series and split chronologically into training, "
  "validation and test sets. All steps are implemented once in a shared module (src/features.py) used by the notebook, "
  "the evaluation and the Streamlit app, so that the deployed model receives exactly the same transformations as in "
  "training. Statistics that depend on the data (company volumes, category frequencies, imputation medians, scaling "
  "parameters) are learned **on the training set only** to avoid leakage.")

doc.add_heading("3.2 Cleaning and correcting erroneous data", 2)
table(pd.DataFrame([
    ["Duplicate complaint IDs", "0 removed", "The primary key must be unique; checked explicitly."],
    ["Type conversion", "2 date columns", "Text timestamps parsed to datetimes (UTC) to derive lags and calendar features."],
    ["No final outcome", f"{LOG['no_outcome_removed']:,} removed", "'In progress' and 'Untimely response' have no label."],
    ["Impossible dates", "0 found", "A complaint cannot be sent before it is received; rule kept for future data."],
    ["Extreme send lags", f"{LOG['send_lag_capped']:,} capped at 60 days", "Routing delays of up to 495 days would dominate "
     "the scale of the feature; capping (winsorising) keeps the information that the case was delayed."],
    ["Leakage columns", "3 dropped", "Company public response, Timely response? and the response itself are only "
     "known after the outcome (Kaufman et al., 2012)."],
], columns=["Step", "Effect", "Justification"]), "Cleaning steps and their rationale.", widths=[3.5, 3.3, 9.2], index=False)
p("Leakage control deserves emphasis. The *company public response* field is written when the company replies and "
  "frequently states that relief was given; *timely response* is likewise determined by the reply. Including either "
  "would yield an impressive but meaningless model that could never be used at intake.")

doc.add_heading("3.3 Missing values", 2)
bullets([
    f"**Sub-issue** ({LOG['missing_sub_issue']:,} rows): replaced by the explicit category 'None' and a binary flag "
    "*has_sub_issue*, because the absence is structural (the issue has no sub-categories). Mode imputation would "
    "invent information.",
    f"**State** ({LOG['missing_state']:,} rows) and US territories/military codes: grouped as 'Other' instead of "
    "dropping rows, since the outcome of these complaints is still informative.",
    "**October 2025 unemployment**: missing for every state in the FRED series (the BLS did not publish state data for "
    "that month, most likely because of the October–November 2025 federal government shutdown). It is filled by "
    "**linear interpolation within each state's monthly series** between September and November – more faithful for a "
    "slowly moving time series than a global mean.",
    "**Remaining numeric gaps** (complaints from 'Other' states have no economic data, about 1%): median imputation "
    "inside the model pipeline, fitted on the training data. The median is robust to the skew observed in Section 2.6.",
])

doc.add_heading("3.4 Joining the data sources", 2)
p("The FRED unemployment series is joined on **state and calendar month of receipt** and per-capita income on "
  "**state** (2025 value), both as validated many-to-one left joins (pandas' validate='many_to_one' guarantees that the "
  "join cannot duplicate complaints). A left join keeps every complaint even when no economic data exist. After the "
  "join, 99% of complaints have both economic values.")

doc.add_heading("3.5 Feature engineering", 2)
table(pd.DataFrame([
    ["is_servicemember, is_older_american", "Parsed from the multi-valued Tags field", "Vulnerable-consumer status may change company behaviour"],
    ["zip_masked", "1 if the ZIP code is masked by the CFPB", "Masking happens for small populations – a proxy for rural/sparse areas"],
    ["month, day_of_week, is_weekend", "Calendar features of the receipt date", "Capture seasonality and filing behaviour"],
    ["company_day_log_volume", "log(1 + complaints against the company that day)", "Identifies mass-complaint campaigns (Section 2.8)"],
    ["company_log_volume", "log(1 + company's complaints in the training period)", "Size/experience of the complaint handler; learned on train only"],
    ["company_grouped", "Top-40 companies by training volume, others → 'Other'", "Controls cardinality (1,850 → 41) while covering ~86% of training complaints"],
    ["region", "US Census region of the state", "Coarser geography, robust for small states"],
    ["unemployment_rate, per_capita_income_k", "Joined FRED indicators", "Test whether economic stress affects outcomes (RQ3)"],
], columns=["Feature", "Construction", "Rationale"]), "Engineered features.", widths=[4.6, 5.4, 6], index=False)
p("Log transforms were applied to count features because complaint volumes span four orders of magnitude; on the "
  "log scale a doubling of volume has the same effect everywhere, which suits the linear model.")

doc.add_heading("3.6 Encoding and scaling", 2)
p("Categorical variables are **one-hot encoded**; levels with fewer than 50 training rows are merged into an "
  "'infrequent' bucket and unseen levels at prediction time are mapped to it, so the deployed model cannot fail on a "
  "new company or issue. One-hot encoding was preferred to ordinal encoding because the categories have no order, and "
  "to target encoding because the latter leaks label information unless carefully cross-fitted. Numeric features are "
  "**standardised** (z-scores) for logistic regression only, because its regularisation penalty treats all coefficients "
  "equally and is therefore sensitive to feature scale; tree-based models split on thresholds and are scale-invariant, "
  "so they receive unscaled values. The final design matrix has 328 columns.")

doc.add_heading("3.7 Training, validation and test split", 2)
split = pd.DataFrame(M["split"]).T
split["rows"] = split["rows"].astype(int).map("{:,}".format)
split["relief rate"] = (split["relief rate"] * 100).map("{:.1f}%".format)
split.insert(0, "Period", ["Jan–Aug 2025", "Sep–Oct 2025", "Nov–Dec 2025"])
split.index.name = "Set"
table(split, "Chronological split.", widths=[3, 4, 3, 3])
p("The data are split **by time** rather than at random. This mirrors deployment – a model trained on past complaints "
  "scores future ones – and prevents episodes such as the January surge, or company-specific campaigns, from appearing "
  "on both sides of the split. The validation set is used to pick each model's decision threshold and to choose the "
  "final model; the test set is used once, at the end. Hyper-parameters are tuned by cross-validation *inside* the "
  "training set. The positive rate drifts from 6.4% (train) to 10.1% (test), a realistic prior shift that the "
  "evaluation must cope with.")

# =================================================================== 4 MODELLING
doc.add_heading("4. Machine Learning Modelling", 1)
doc.add_heading("4.1 Summary of modelling", 2)
p("Four **supervised** classifiers representing different inductive biases were trained on the same features – "
  "a linear model (logistic regression, with two imbalance strategies), a bagging ensemble (random forest) and a "
  "boosting ensemble (XGBoost) – and compared with a majority-class baseline. Each was tuned with randomised search and "
  "3-fold stratified cross-validation optimising PR-AUC, given a decision threshold on the validation set, and evaluated "
  f"on the test set. **{BEST}** was selected as the final model.")

doc.add_heading("4.2 Justification of the algorithms", 2)
p("The algorithms were chosen to answer RQ2 by contrasting assumptions, not to try everything available:", )
bullets([
    "**Majority baseline** (DummyClassifier) – predicts the class prior. It anchors every metric: a model is only useful "
    "if it clearly beats it.",
    "**Logistic regression** models the log-odds of relief as a linear combination of the features. It assumes "
    "additive, linear effects on the logit and independent observations, and is biased towards simple decision "
    "boundaries – it cannot represent 'this issue matters only for this company' unless such interactions are created "
    "by hand. Its strengths are interpretability (coefficients are log-odds ratios), well-understood regularisation and "
    "speed on sparse one-hot data, which make it the natural, transparent benchmark (Hastie, Tibshirani and Friedman, "
    "2009). Imbalance is handled with class weights inversely proportional to class frequency.",
    "**Logistic regression + SMOTE** keeps the same model but rebalances the training data by synthesising minority "
    "examples between nearest neighbours (Chawla et al., 2002). It tests whether *data-level* rebalancing beats "
    "*algorithm-level* reweighting (He and Garcia, 2009). SMOTE assumes that interpolating between neighbours yields "
    "realistic points – questionable for one-hot features, which is exactly what the comparison reveals.",
    "**Random forest** averages many deep decision trees, each grown on a bootstrap sample with a random subset of "
    "features at every split (Breiman, 2001). It makes no linearity or distributional assumptions, captures interactions "
    "automatically, is robust to outliers and skew, and its averaging reduces the high variance of single trees. Its "
    "biases: impurity-based splits favour high-cardinality features, and probability estimates are compressed toward "
    "the middle. 'balanced_subsample' class weights handle imbalance.",
    "**XGBoost** builds trees sequentially, each fitting the gradient of the loss of the current ensemble, with "
    "shrinkage, column/row subsampling and L2 regularisation to control overfitting (Chen and Guestrin, 2016). Boosting "
    "reduces bias rather than variance and is usually the strongest method on heterogeneous tabular data, at the cost of "
    "more hyper-parameters and lower transparency. Imbalance is handled with scale_pos_weight = negatives/positives "
    "(≈ 14.6 on the training set).",
])
p("Algorithms covered in the module but not used were rejected on reasoned grounds: k-NN scales poorly to 230,000 rows "
  "in 328 sparse dimensions and its distance metric is not meaningful for one-hot data; Gaussian Naïve Bayes assumes "
  "conditionally independent, normally distributed features, which the binary one-hot design violates; SVMs with "
  "non-linear kernels are computationally prohibitive at this size; and a neural network would add opacity without a "
  "clear expected gain on tabular data of this kind.")

doc.add_heading("4.3 Hyper-parameter tuning and model selection per algorithm", 2)
p("Hyper-parameters were tuned with **RandomizedSearchCV** (Bergstra and Bengio, 2012) using **3-fold stratified "
  "cross-validation** on a stratified 80,000-row subsample of the training set; stratification preserves the 6.4% "
  "positive rate in every fold. Random search was preferred to grid search because only a few hyper-parameters "
  "matter for each model and random sampling covers them more efficiently for the same budget. The scoring function "
  "was **average precision (PR-AUC)** – the same primary metric used for final selection. The best configuration was "
  "then refitted on the full 231,906-row training set.")
table(pd.DataFrame([
    ["Logistic Regression", "C ∈ [0.001, 10] (log-uniform); penalty ∈ {L1, L2}", "15", "C = 0.061, L1", "0.351"],
    ["LR + SMOTE", "C ∈ [0.001, 10]; k-neighbours ∈ {3, 5, 9}", "8", "C = 0.254, k = 9", "0.350"],
    ["Random Forest", "n_estimators 100–300; max_depth {8,12,16,24}; min_samples_leaf 1–30; max_features {sqrt, 0.2, 0.4}",
     "8", "152 trees, depth 24, leaf 22, max_features 0.4", "0.363"],
    ["XGBoost", "n_estimators 200–700; learning_rate 0.02–0.3; max_depth 3–9; min_child_weight 1–20; subsample 0.6–1; "
     "colsample 0.5–1; λ 0.1–10", "30", "630 trees, lr 0.028, depth 7, min_child_weight 8, subsample 0.76, colsample 0.72, λ 0.22",
     "0.372"],
], columns=["Model", "Search space", "Iterations", "Selected", "CV PR-AUC"]),
    "Hyper-parameter search spaces and selected values (3-fold stratified CV).", widths=[2.8, 6.2, 1.7, 4.2, 1.6], index=False, font=9)
p("The selected values are interpretable. Logistic regression chose a **small C (strong regularisation) with an L1 "
  "penalty**, which kept only 187 of the 328 coefficients non-zero – evidence that only a subset of categories "
  "matters. SMOTE preferred the largest neighbourhood (k = 9), i.e. the smoothest interpolation. The random forest "
  "preferred **deep trees with large leaves (22)** – depth to capture company × issue interactions, large leaves to "
  "avoid memorising rare combinations. XGBoost chose a **low learning rate with many trees** and moderate depth, the "
  "classic recipe for good generalisation in boosting, together with row and column subsampling for variance "
  "reduction.")
p("For each model, the **decision threshold** was then chosen on the validation set as the value that maximises F1. "
  "Because class weighting inflates scores, the optimal thresholds are high (0.72–0.81) rather than 0.5 – a reminder "
  "that the default threshold is arbitrary for re-weighted models.")

doc.add_heading("4.4 Justification of the evaluation metrics", 2)
p("Metrics were chosen for an imbalanced triage problem in which missing a harmed consumer (false negative) is "
  "costly, but flagging too many complaints (false positive) wastes analysts' time:")
bullets([
    "**PR-AUC (average precision) – primary metric.** Summarises precision across all recall levels and, unlike ROC-AUC, "
    "is sensitive to performance on the rare positive class; its random baseline equals the prevalence (≈0.10 on test), "
    "which makes improvements easy to read (Davis and Goadrich, 2006; Saito and Rehmsmeier, 2015).",
    "**ROC-AUC** – the probability that a random relief complaint is scored above a random non-relief one; threshold-free "
    "and comparable with other studies, but optimistic under imbalance because the many true negatives inflate the TNR.",
    "**Recall / TPR and Precision** – the share of harmed consumers found, and the share of flagged complaints that are "
    "real relief cases; they express the operational trade-off directly.",
    "**TNR (specificity)** – how many no-relief complaints are correctly left in the normal queue.",
    "**F1** – harmonic mean of precision and recall, used to pick the threshold; and **balanced accuracy** as a "
    "prevalence-independent alternative to accuracy.",
    "**Top-10% capture** – the share of all relief cases found when only the 10% highest-scored complaints are "
    "reviewed: the metric closest to how a complaints team with limited capacity would use the model.",
])
p("Accuracy is deliberately not used: at 90–93% negatives it rewards trivial models. Because the test prevalence "
  "differs from training, threshold-free metrics (PR-AUC, ROC-AUC) are given priority for model comparison.")

doc.add_heading("4.5 Results", 2)
cols = ["PR-AUC", "ROC-AUC", "Precision", "Recall (TPR)", "TNR", "F1", "Balanced acc.", "Threshold"]
vt = pd.DataFrame(VAL).T[cols].astype(float)
vt.index.name = "Model"
table(vt, "Validation results (Sep–Oct 2025, n = 44,455); thresholds chosen here.", font=9,
      widths=[4.2, 1.5, 1.5, 1.6, 1.6, 1.4, 1.4, 1.6, 1.6])
tt = pd.DataFrame(TEST).T[["PR-AUC", "ROC-AUC", "Precision", "Recall (TPR)", "TNR", "F1", "Top-10% capture"]].astype(float)
tt.index.name = "Model"
table(tt, "Test results (Nov–Dec 2025, n = 45,284) with validation-chosen thresholds.", font=9,
      widths=[4.2, 1.6, 1.6, 1.7, 1.7, 1.5, 1.5, 1.8])
figure("10_pr_roc_curves", "Precision–recall (left) and ROC (right) curves on the test set.")
figure("11_confusion_matrices", "Test-set confusion matrices at the validation-chosen thresholds.")

doc.add_heading("4.6 Comparison of models and choice of the final model", 2)
x, lr, rf, sm = TEST["XGBoost"], TEST["Logistic Regression"], TEST["Random Forest"], TEST["Logistic Regression + SMOTE"]
base = TEST["Baseline (majority)"]
p(f"All learned models beat the baseline by a wide margin: on the test set PR-AUC rises from {base['PR-AUC']:.3f} "
  f"(prevalence) to between {lr['PR-AUC']:.3f} and {x['PR-AUC']:.3f}, i.e. the models rank relief complaints about "
  f"three times better than chance. The ranking of models is identical on cross-validation, validation and test "
  f"(XGBoost > random forest > the two logistic regressions), which makes the comparison credible rather than an "
  f"artefact of one split.")
bullets([
    f"**XGBoost** has the best PR-AUC ({x['PR-AUC']:.3f}), ROC-AUC ({x['ROC-AUC']:.3f}), recall ({x['Recall (TPR)']:.3f}), "
    f"F1 ({x['F1']:.3f}) and top-10% capture ({x['Top-10% capture']:.3f}). At its threshold it finds "
    f"{int(x['TP']):,} of the {int(x['TP'] + x['FN']):,} relief complaints, at the price of the lowest TNR ({x['TNR']:.3f}).",
    f"**Random forest** is a close second (PR-AUC {rf['PR-AUC']:.3f}). Both ensembles outperform logistic regression, "
    "confirming the EDA expectation that interactions between company, product and issue carry signal that an additive "
    "model misses.",
    f"**Logistic regression** reaches PR-AUC {lr['PR-AUC']:.3f} – a respectable, fully interpretable benchmark that "
    "has the highest precision and TNR, so it would suit a setting where false alarms are expensive.",
    f"**SMOTE vs class weights**: PR-AUC {sm['PR-AUC']:.3f} vs {lr['PR-AUC']:.3f} – no meaningful difference, while "
    "SMOTE doubles training time. With 15,000 positive training examples the minority class is not data-starved, and "
    "interpolated one-hot vectors are not realistic complaints, so simple re-weighting is the better choice here.",
])
p(f"**Final model: XGBoost.** It was selected by the pre-declared rule – highest validation PR-AUC "
  f"({VAL['XGBoost']['PR-AUC']:.3f}) – and the test set confirmed the choice without being used for it. The gap to the "
  "random forest is small (≈0.004–0.007 PR-AUC), so the decision also considers practicality: XGBoost trains faster "
  "(≈3 minutes including tuning vs ≈5 minutes), produces a smaller model file and is easier to update. If regulators "
  "required full transparency, the logistic regression would be the defensible alternative at a cost of about 0.02 "
  "PR-AUC.")
figure("13_gains_curve", "Cumulative gains of XGBoost on the test set.", 10.5)
p(f"In operational terms (Figure 13), reviewing the 10% of complaints with the highest XGBoost scores finds "
  f"{x['Top-10% capture'] * 100:.0f}% of all relief cases, and reviewing 30% finds about three quarters (74%) – a substantial "
  "gain over reviewing in arrival order. Precision of about 0.31 at the chosen threshold means that roughly one in three "
  "flagged complaints actually leads to relief, three times the base rate.")

doc.add_heading("4.7 Interpretation, robustness and ablation", 2)
figure("15_xgb_importance", "XGBoost feature importance (gain), top 20 one-hot features.", 15)
p("The most important features are issue types that describe a concrete, refundable loss – *fees or interest* and *a "
  "problem with a purchase shown on your statement* – followed by company identity (Block, Bank of America, Citibank) "
  "and product. The logistic-regression coefficients tell the same story with signs: fee and purchase disputes raise "
  "the odds of relief, while student-loan and mortgage complaints, and complaints against Block, Early Warning Services and the credit bureaus, lower them. The "
  "agreement between two very different algorithms increases confidence that these are genuine patterns rather than "
  "artefacts of one model.")
p("**Within-product performance.** Because product prevalence differs so much, the XGBoost scores were also evaluated "
  "inside each product. ROC-AUC stays between 0.72 (student loans) and 0.85 (money transfer), showing that the model "
  "ranks complaints well even when product is held constant.")
p("**Ablation (RQ3).** Re-training XGBoost without selected features gave validation PR-AUC of 0.364 (all features), "
  "0.365 without the two FRED economic variables, 0.363 without the same-day volume feature and 0.355 without company "
  "volume. The joined economic indicators therefore **add no predictive value** once company and issue are known – an "
  "honest negative result that answers RQ3 – whereas the engineered company-volume feature contributes clearly.")
p("**Calibration.** Class-weighting and SMOTE inflate predicted probabilities (calibration plot in the notebook), so "
  "scores should be read as rankings. If probabilities were shown to users, isotonic or Platt calibration on the "
  "validation set would be required (Niculescu-Mizil and Caruana, 2005).")

# =================================================================== 5 CONCLUSION
doc.add_heading("5. Conclusion", 1)
doc.add_heading("5.1 Key findings", 2)
bullets([
    "**RQ1.** Monetary relief is rare (7.2%) and depends mainly on *what* the complaint is about and *which company* "
    "receives it: fee/interest and purchase disputes about cards and bank accounts are by far the most likely to be "
    "refunded, while student-loan, mortgage and payment-app complaints rarely are. Relief rates rose through 2025, and a "
    "mass-complaint episode in January coincided with CFPB enforcement actions against two payment-app operators.",
    f"**RQ2.** Tree ensembles outperform linear models; tuned XGBoost achieved test PR-AUC {x['PR-AUC']:.3f} "
    f"(baseline {base['PR-AUC']:.3f}) and ROC-AUC {x['ROC-AUC']:.3f}, finding {x['Top-10% capture'] * 100:.0f}% of relief "
    "cases in the top-scored 10% of complaints. Class weighting was as effective as SMOTE and cheaper.",
    "**RQ3.** State unemployment and income, although cleanly joined, did not improve predictions.",
])
doc.add_heading("5.2 Interpretation of results", 2)
p("The model is useful for **ranking and prioritisation**, not for deciding individual cases: two thirds of flagged "
  "complaints will not receive relief, and more than 40% of relief cases are missed at the chosen threshold. Moderate "
  "performance is expected because the decisive information – the consumer's narrative, account history and the "
  "company's investigation – is not in the structured data. The strong role of company identity shows that outcomes "
  "reflect company policy as much as complaint merit; this is itself a valuable supervisory insight, since large "
  "differences between similar firms may indicate inconsistent treatment of consumers. Finally, the steady upward drift "
  "in the relief rate means any deployed model must be monitored and periodically re-trained.")
doc.add_heading("5.3 Limitations", 2)
bullets([
    "Complaints are self-selected: consumers who complain to a regulator are not a random sample of harmed consumers.",
    "The label records what companies *reported*; companies may differ in how they classify relief.",
    "Only one year of data and one chronological test window (Nov–Dec) were used; seasonal effects are not fully "
    "separable from drift.",
    "The free-text narrative, which likely carries most of the signal, was excluded to keep the study tabular.",
    "Tuning was performed on an 80k-row subsample for compute reasons; a larger search might improve results slightly.",
    "The FRED economic data are at state level – far coarser than the consumer's actual circumstances.",
])
doc.add_heading("5.4 Future work and ethical considerations", 2)
p("Future work should add text features from the consumer narrative (TF-IDF or transformer embeddings), use several "
  "years with rolling-origin validation to separate drift from seasonality, calibrate the probabilities, and test "
  "company-level target encoding with proper cross-fitting.")
p("Ethically, the model must remain a **decision-support** tool: a low score must never be a reason to ignore a "
  "complaint, because the costs of false negatives fall on consumers who may already be vulnerable. Servicemember and "
  "older-American flags are protected-group proxies; before any deployment the error rates should be audited across "
  "these groups and across states so that the model does not systematically deprioritise them (Barocas, Hardt and "
  "Narayanan, 2023). Because company identity is a strong feature, the model can entrench existing patterns – "
  "companies that have historically refused relief would keep receiving low priority. The data contain no names, and "
  "CFPB masks ZIP codes in small areas, but scores should still not be published at the level of individual "
  "consumers.")

# =================================================================== references
doc.add_heading("References", 1)
refs = [
    "Anthropic (2026) *Claude Opus 5.5* [Large language model, used through Claude Code]. Available at: "
    "https://www.anthropic.com/claude (Accessed: 4 December 2026).",
    "Barocas, S., Hardt, M. and Narayanan, A. (2023) *Fairness and Machine Learning: Limitations and Opportunities*. "
    "Cambridge, MA: MIT Press.",
    "Bergstra, J. and Bengio, Y. (2012) 'Random search for hyper-parameter optimization', *Journal of Machine Learning "
    "Research*, 13, pp. 281–305.",
    "Breiman, L. (2001) 'Random forests', *Machine Learning*, 45(1), pp. 5–32.",
    "Chawla, N.V., Bowyer, K.W., Hall, L.O. and Kegelmeyer, W.P. (2002) 'SMOTE: synthetic minority over-sampling "
    "technique', *Journal of Artificial Intelligence Research*, 16, pp. 321–357.",
    "Chen, T. and Guestrin, C. (2016) 'XGBoost: a scalable tree boosting system', in *Proceedings of the 22nd ACM SIGKDD "
    "International Conference on Knowledge Discovery and Data Mining*. San Francisco, pp. 785–794.",
    "Consumer Financial Protection Bureau (2024) *Early Warning Services, LLC; Bank of America, N.A.; JPMorgan Chase "
    "Bank, N.A.; Wells Fargo Bank, N.A.* [Enforcement action]. Available at: https://www.consumerfinance.gov/enforcement/"
    "actions/early-warning-services-llc-bank-of-america-na-jpmorgan-chase-bank-na-wells-fargo-bank-na/ (Accessed: 27 "
    "November 2026).",
    "Consumer Financial Protection Bureau (2025) *CFPB orders operator of Cash App to pay $175 million and fix its "
    "failures on fraud*. Available at: https://www.consumerfinance.gov/about-us/newsroom/cfpb-orders-operator-of-cash-app-"
    "to-pay-175-million-and-fix-its-failures-on-fraud (Accessed: 27 November 2026).",
    "Consumer Financial Protection Bureau (2026a) *Consumer Complaint Database*. Available at: "
    "https://www.consumerfinance.gov/data-research/consumer-complaints/ (Accessed: 27 November 2026).",
    "Cramér, H. (1946) *Mathematical Methods of Statistics*. Princeton: Princeton University Press.",
    "Davis, J. and Goadrich, M. (2006) 'The relationship between precision-recall and ROC curves', in *Proceedings of "
    "the 23rd International Conference on Machine Learning*. Pittsburgh, pp. 233–240.",
    "Federal Reserve Bank of St. Louis (2026) *FRED Economic Data: state unemployment rate and per capita personal "
    "income series*. Available at: https://fred.stlouisfed.org/ (Accessed: 27 November 2026).",
    "Hastie, T., Tibshirani, R. and Friedman, J. (2009) *The Elements of Statistical Learning: Data Mining, Inference, "
    "and Prediction*. 2nd edn. New York: Springer.",
    "He, H. and Garcia, E.A. (2009) 'Learning from imbalanced data', *IEEE Transactions on Knowledge and Data "
    "Engineering*, 21(9), pp. 1263–1284.",
    "Kaufman, S., Rosset, S., Perlich, C. and Stitelman, O. (2012) 'Leakage in data mining: formulation, detection, and "
    "avoidance', *ACM Transactions on Knowledge Discovery from Data*, 6(4), article 15.",
    "Lemaître, G., Nogueira, F. and Aridas, C.K. (2017) 'Imbalanced-learn: a Python toolbox to tackle the curse of "
    "imbalanced datasets in machine learning', *Journal of Machine Learning Research*, 18(17), pp. 1–5.",
    "Niculescu-Mizil, A. and Caruana, R. (2005) 'Predicting good probabilities with supervised learning', in "
    "*Proceedings of the 22nd International Conference on Machine Learning*. Bonn, pp. 625–632.",
    "Pedregosa, F. et al. (2011) 'Scikit-learn: machine learning in Python', *Journal of Machine Learning Research*, 12, "
    "pp. 2825–2830.",
    "Saito, T. and Rehmsmeier, M. (2015) 'The precision-recall plot is more informative than the ROC plot when "
    "evaluating binary classifiers on imbalanced datasets', *PLoS ONE*, 10(3), e0118432.",
]
for r in refs:
    para = doc.add_paragraph()
    para.paragraph_format.left_indent = Cm(1)
    para.paragraph_format.first_line_indent = Cm(-1)
    _add_inline(para, r)

# =================================================================== appendix
doc.add_heading("Appendix A. Implementation and reproducibility", 1)
p("Software: Python 3.11, pandas, scikit-learn (Pedregosa et al., 2011), imbalanced-learn (Lemaître, Nogueira and "
  "Aridas, 2017), XGBoost, matplotlib/seaborn, Plotly and Streamlit. All versions are pinned in requirements.txt and the "
  "complete environment in requirements-lock.txt; a Dockerfile provides a fully containerised alternative. Random seeds "
  "are fixed (42).")
bullets([
    f"Git repository: {REPO_URL}",
    f"Deployed Streamlit application: {APP_URL}",
    "Notebook: notebooks/CFPB_Monetary_Relief.ipynb (sections A–F matching the coursework brief).",
    "Rebuild: python scripts/download_data.py, then run the notebook; start the app with streamlit run app/Home.py.",
])
p("The Streamlit application has five pages: a Data Explorer (filters, distributions, correlation matrix, state map), "
  "Preprocessing (cleaning log, join, interactive grouping and scaling demonstrations, split), Model Training "
  "(interactive training with user-chosen algorithms and hyper-parameters), Evaluation (metrics dashboard, threshold "
  "slider with live confusion matrix, ROC/PR/gains curves) and Predict (single-complaint and batch CSV scoring).")

# =================================================================== AI declaration
doc.add_heading("Appendix B. Declaration of the use of generative AI", 1)
p("In the interest of academic transparency, I declare that a generative AI assistant, Claude Opus 5.5 by Anthropic "
  "(Anthropic, 2026), used through the Claude Code tool, was used substantially in producing this coursework. The "
  "table below states what it was used for.")
table(pd.DataFrame({
    "Part of the coursework": [
        "Dataset search and forum reservation",
        "Data download and cleaning code (scripts/, src/)",
        "Jupyter Notebook (analysis, models, evaluation)",
        "Streamlit application and deployment",
        "Git repository, README, requirements, Dockerfile",
        "Text of this report",
    ],
    "Use of AI": [
        "AI proposed candidate datasets; the student chose the dataset and approved the forum post",
        "Written by the AI",
        "Generated and executed by the AI",
        "Written by the AI; deployed with the student signing in to the accounts",
        "Written by the AI",
        "Drafted by the AI; figures checked against the notebook output",
    ],
}), "Table B1. Use of generative AI in this coursework", widths=[6, 10], index=False)
p("All numerical results in this report come from actually running the code on the data; they were not produced "
  "by the language model. The student directed the work, made the decisions recorded above and takes "
  "responsibility for the submission, and is prepared to explain every part of it in the viva voce.")

doc.core_properties.author = STUDENT_ID
doc.core_properties.title = "MLDA CW1 – Predicting Monetary Relief in CFPB Complaints"
doc.save(OUT)
print("Saved", OUT)
