"""
Framingham Phase 2 - Stroke prediction app (Streamlit)

Run locally:   streamlit run app.py
Online:        Streamlit Community Cloud, linked to the GitHub repo
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, roc_auc_score, average_precision_score

RANDOM_STATE = 42
DATA_URL = ("https://raw.githubusercontent.com/LUCE-Blockchain/Databases-for-teaching/"
            "refs/heads/main/Framingham%20Dataset.csv")

column_numerical = ["AGE", "CIGPDAY", "SYSBP", "DIABP", "TOTCHOL", "GLUCOSE", "HEARTRTE", "BMI"]
features_bio = ["SYSBP", "DIABP", "TOTCHOL", "GLUCOSE", "HEARTRTE", "BMI"]
features_standard = ["AGE", "SEX"]
final_features = features_standard + features_bio      # biomarker feature set = final model

labels = {
    "AGE": "Age (years)",
    "CIGPDAY": "Cigarettes per day",
    "SYSBP": "Systolic blood pressure (mmHg)",
    "DIABP": "Diastolic blood pressure (mmHg)",
    "TOTCHOL": "Total cholesterol (mg/dL)",
    "GLUCOSE": "Glucose (mg/dL)",
    "HEARTRTE": "Heart rate (beats/min)",
    "BMI": "BMI (kg/m²)",
    "STROKE": "Stroke",
    "SEX": "Sex",
    "CURSMOKE": "Smoking",
}

st.set_page_config(page_title="Framingham stroke prediction", layout="wide")


# ---------------------------------------------------------------------------
# 1. Data: same steps as in the notebook (period 1, no previous stroke)
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    df_raw = pd.read_csv(DATA_URL)
    cols = ["AGE", "SEX", "CURSMOKE", "CIGPDAY", "SYSBP", "DIABP", "TOTCHOL",
            "GLUCOSE", "HEARTRTE", "BMI", "STROKE", "PERIOD", "PREVSTRK"]
    df = df_raw[cols].copy()
    df = df[df["PERIOD"] == 1]
    df = df[df["PREVSTRK"] == 0]
    return df


@st.cache_data
def make_desc(df):
    """Copy with readable labels, only used for tables and plots."""
    d = df.copy()
    d["SEX"] = d["SEX"].map({1: "Male", 2: "Female"})
    d["CURSMOKE"] = d["CURSMOKE"].map({0: "Non-smoker", 1: "Smoker"})
    d["STROKE"] = d["STROKE"].map({0: "No stroke", 1: "Stroke"})
    d["AGE_GROUP"] = pd.cut(d["AGE"], bins=[30, 45, 55, 70], labels=["32-45", "46-55", "56-70"])
    return d


# ---------------------------------------------------------------------------
# 2. Final model: tuned + balanced Logistic Regression on the biomarker set
#    (same split, settings and threshold method as in the notebook)
# ---------------------------------------------------------------------------
@st.cache_resource
def train_final_model(df):
    X = df[final_features]
    y = df["STROKE"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.01, class_weight="balanced", max_iter=1000),
    )

    # Threshold for >= 80% sensitivity, from out-of-fold predictions on the training set
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    fpr, tpr, thresholds = roc_curve(y_train, oof)
    threshold = thresholds[np.argmax(tpr >= 0.80)]

    model.fit(X_train, y_train)
    prob_test = model.predict_proba(X_test)[:, 1]
    test_scores = {
        "AUC": roc_auc_score(y_test, prob_test),
        "AP": average_precision_score(y_test, prob_test),
    }
    return model, threshold, test_scores


df = load_data()
df_desc = make_desc(df)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("Framingham – Phase 2")
page = st.sidebar.radio(
    "Go to",
    ["1. Cohort summary", "2. Interactive plots", "3. Stroke prediction"],
)
st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Research question**  \n"
    "Are lifestyle factors or biomarkers or a combination better in predicting stroke?"
)

# ---------------------------------------------------------------------------
# Page 1: cohort summary
# ---------------------------------------------------------------------------
if page == "1. Cohort summary":
    st.title("Summary of the cohort")
    st.write(
        "Final clean data: period 1 of the Framingham study, patients without a previous "
        "stroke. In period 1 every patient appears once, so one row is one patient. "
        "Missing values are not imputed here (that happens inside the model pipeline), "
        "so *count* shows how many patients have a value."
    )

    n = len(df_desc)
    n_stroke = (df_desc["STROKE"] == "Stroke").sum()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Patients", f"{n}")
    c2.metric("Women", f"{(df_desc['SEX'] == 'Female').mean() * 100:.1f}%")
    c3.metric("Smokers", f"{(df_desc['CURSMOKE'] == 'Smoker').mean() * 100:.1f}%")
    c4.metric("Stroke during follow-up", f"{n_stroke} ({n_stroke / n * 100:.1f}%)")

    st.subheader("Categorical variables")
    cols = st.columns(3)
    for col, var in zip(cols, ["SEX", "CURSMOKE", "STROKE"]):
        table = pd.DataFrame({
            "n": df_desc[var].value_counts(),
            "%": (df_desc[var].value_counts(normalize=True) * 100).round(1),
        })
        col.markdown(f"**{labels[var]}**")
        col.dataframe(table)

    st.subheader("Numerical variables (whole cohort)")
    table_all = df_desc[column_numerical].agg(
        ["count", "mean", "median", "std", "min", "max"]).T.round(1)
    st.dataframe(table_all)

    st.subheader("Numerical variables: stroke vs no stroke")
    table_stroke = df_desc.groupby("STROKE")[column_numerical].agg(
        ["mean", "median", "std"]).T.round(1)
    st.dataframe(table_stroke)
    st.write(
        "Patients with a stroke are older and have a higher systolic and diastolic "
        "blood pressure. Cholesterol, heart rate and cigarettes per day are almost the same "
        "in both groups. The outcome is imbalanced (much more 'no stroke' than 'stroke')."
    )

    st.subheader("Stroke % by age group and smoking")
    fig, ax = plt.subplots(figsize=(7, 4))
    plot_df = df_desc.assign(STROKE_PCT=(df_desc["STROKE"] == "Stroke") * 100)
    sns.barplot(data=plot_df, x="AGE_GROUP", y="STROKE_PCT", hue="CURSMOKE",
                errorbar=None, ax=ax)
    ax.set_xlabel("Age group (years)")
    ax.set_ylabel("Patients with a stroke (%)")
    ax.legend(title="")
    st.pyplot(fig)
    st.write(
        "Smokers are on average younger than non-smokers. Younger people get fewer strokes, "
        "so in the total numbers the effect of smoking is hidden. Within each age group, "
        "smokers have a higher stroke % than non-smokers."
    )

# ---------------------------------------------------------------------------
# Page 2: interactive plots (input from the user)
# ---------------------------------------------------------------------------
elif page == "2. Interactive plots":
    st.title("Interactive visualisation")
    st.write("Choose a variable, a group and a plot type. "
             "The plot shows the distribution of the variable for each group.")

    c1, c2, c3 = st.columns(3)
    variable = c1.selectbox("Variable", column_numerical, format_func=lambda v: labels[v])
    group_by = c2.selectbox("Group by", ["STROKE", "SEX", "CURSMOKE"],
                            format_func=lambda v: labels[v])
    plot_type = c3.radio("Plot type", ["Histogram", "Boxplot"], horizontal=True)

    age_range = st.slider("Age range", int(df_desc["AGE"].min()), int(df_desc["AGE"].max()),
                          (int(df_desc["AGE"].min()), int(df_desc["AGE"].max())))
    data = df_desc[df_desc["AGE"].between(*age_range)]

    fig, ax = plt.subplots(figsize=(9, 5))
    if plot_type == "Histogram":
        sns.histplot(data=data, x=variable, hue=group_by, stat="percent",
                     common_norm=False, kde=True, ax=ax)
        ax.set_ylabel("Patients (%)")
        ax.set_xlabel(labels[variable])
    else:
        sns.boxplot(data=data, x=group_by, y=variable, ax=ax)
        ax.set_xlabel("")
        ax.set_ylabel(labels[variable])
    ax.set_title(f"{labels[variable]} by {labels[group_by].lower()} "
                 f"(age {age_range[0]}-{age_range[1]}, n = {len(data)})")
    st.pyplot(fig)

    st.caption("Histogram: every group adds up to 100%, so the small stroke group "
               "can be compared with the large no-stroke group.")

    st.markdown("**Mean per group (selected age range)**")
    st.dataframe(data.groupby(group_by)[variable].agg(["count", "mean", "median", "std"]).round(1))

# ---------------------------------------------------------------------------
# Page 3: final model with own input values
# ---------------------------------------------------------------------------
else:
    st.title("Stroke prediction with the final model")
    model, threshold, test_scores = train_final_model(df)

    st.write(
        "Final model: tuned and balanced **Logistic Regression** (C = 0.01) on the "
        "**biomarker feature set** (age, sex, blood pressure, cholesterol, glucose, "
        "heart rate, BMI)."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Test AUC", f"{test_scores['AUC']:.3f}")
    c2.metric("Test AP", f"{test_scores['AP']:.3f}")
    c3.metric("Threshold (≥ 80% sensitivity)", f"{threshold:.3f}")

    st.subheader("Fill in the patient values")
    c1, c2, c3, c4 = st.columns(4)
    age = c1.number_input("Age (years)", 30, 80, 55)
    sex = c2.selectbox("Sex", ["Male", "Female"])
    sysbp = c3.number_input("Systolic BP (mmHg)", 80.0, 300.0, 130.0, step=1.0)
    diabp = c4.number_input("Diastolic BP (mmHg)", 40.0, 150.0, 82.0, step=1.0)
    totchol = c1.number_input("Total cholesterol (mg/dL)", 100.0, 700.0, 235.0, step=1.0)
    glucose = c2.number_input("Glucose (mg/dL)", 40.0, 400.0, 80.0, step=1.0)
    heartrte = c3.number_input("Heart rate (beats/min)", 40.0, 150.0, 75.0, step=1.0)
    bmi = c4.number_input("BMI (kg/m²)", 15.0, 57.0, 25.5, step=0.1)

    if diabp >= sysbp:
        st.warning("Diastolic blood pressure should be lower than systolic blood pressure.")

    patient = pd.DataFrame([{
        "AGE": age, "SEX": 1 if sex == "Male" else 2,
        "SYSBP": sysbp, "DIABP": diabp, "TOTCHOL": totchol,
        "GLUCOSE": glucose, "HEARTRTE": heartrte, "BMI": bmi,
    }])[final_features]

    score = model.predict_proba(patient)[0, 1]
    high = score >= threshold

    st.subheader("Result")
    st.metric("Model score", f"{score:.2f}")
    if high:
        st.error(f"Score ≥ {threshold:.3f}: the model classifies this patient as **higher risk** of stroke.")
    else:
        st.success(f"Score < {threshold:.3f}: the model classifies this patient as **lower risk** of stroke.")

    st.caption(
        "The model uses balanced class weights, so the score is not a calibrated probability "
        "and should not be read as the real chance of a stroke. This app is a study project, "
        "not a clinical tool."
    )

    with st.expander("Which features push the score up or down?"):
        coef = pd.Series(model.named_steps["logisticregression"].coef_[0],
                         index=final_features).sort_values()
        fig, ax = plt.subplots(figsize=(7, 4))
        coef.plot.barh(ax=ax, color=["tab:blue" if c < 0 else "tab:red" for c in coef])
        ax.axvline(0, color="black", linestyle="--")
        ax.set_xlabel("Standardized coefficient")
        st.pyplot(fig)
        st.write("Age and blood pressure have the largest positive effect on the score.")
