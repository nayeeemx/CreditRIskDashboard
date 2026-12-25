from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (brier_score_loss, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DB = Path(__file__).with_name("lending_club.duckdb")
NUM = ["loan_amount", "interest_rate", "term_months", "annual_income", "dti"]
st.set_page_config(page_title="Credit Risk Lab", layout="wide")


@st.cache_resource
def connect():
    return duckdb.connect(str(DB), read_only=True,
                          config={"enable_external_access": False})


@st.cache_data(show_spinner=False)
def q(sql):
    return connect().cursor().execute(sql).df()


def show_query(sql):
    st.code(sql, language="sql")
    df = q(sql)
    st.dataframe(df, use_container_width=True, hide_index=True)
    return df


# ---------- model ----------
@st.cache_resource(show_spinner="Training PD model...")
def train(features, C, split, rows):
    df = q(f"""
        SELECT * FROM (
            SELECT {', '.join(NUM)}, purpose, grade, ead, issue_date,
                   CASE WHEN loan_status IN ('Charged Off','Default') THEN 1 ELSE 0 END AS y
            FROM loanstats_clean
            WHERE loan_status IN ('Fully Paid','Charged Off','Default')
        ) USING SAMPLE reservoir({rows} ROWS) REPEATABLE (42)
    """).dropna()
    if split == "Out-of-time":
        df = df.sort_values("issue_date")
        cut = int(len(df) * 0.75)
        tr, te = df.iloc[:cut], df.iloc[cut:]
    else:
        tr, te = train_test_split(df, test_size=0.25, stratify=df.y, random_state=42)
    num = [f for f in features if f != "purpose"]
    steps = [("num", StandardScaler(), num)]
    if "purpose" in features:
        steps.append(("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), ["purpose"]))
    model = Pipeline([("prep", ColumnTransformer(steps, sparse_threshold=0)),
                      ("lr", LogisticRegression(C=C, max_iter=2000))])
    model.fit(tr[list(features)], tr.y)
    te = te.assign(pd_hat=model.predict_proba(te[list(features)])[:, 1])
    return model, tr, te


def current_model():
    if "params" not in st.session_state:
        st.info("Train a model in PD modelling first.")
        st.stop()
    return train(*st.session_state.params)


# ---------- pages ----------
def portfolio():
    st.title("Portfolio analytics and SQL explorer")
    marts, explore, custom = st.tabs(["Data marts", "Portfolio analysis", "Custom SQL"])
    with marts:
        tables = q("SELECT table_name FROM information_schema.tables "
                   "WHERE table_schema='main' ORDER BY 1").table_name.tolist()
        t = st.selectbox("Table", tables)
        st.dataframe(q(f'DESCRIBE "{t}"')[["column_name", "column_type"]], hide_index=True)
        show_query(f'SELECT *\nFROM "{t}"\nLIMIT 100')
    with explore:
        dim = st.selectbox("Break down by", ["grade", "sub_grade", "purpose",
                                             "term_months", "risk_band", "addr_state"])
        grades = st.multiselect("Grades", list("ABCDEFG"), default=list("ABCDEFG"))
        if grades:
            inside = ",".join(f"'{g}'" for g in grades)
            df = show_query(f"""SELECT {dim},
       COUNT(*) AS loans,
       SUM(ead) AS exposure,
       100.0 * AVG(is_default) AS default_rate_pct
FROM loanstats_clean
WHERE grade IN ({inside})
GROUP BY {dim}
ORDER BY {dim}""")
            metric = st.radio("Chart", ["default_rate_pct", "exposure", "loans"], horizontal=True)
            st.plotly_chart(px.bar(df, x=dim, y=metric), use_container_width=True)
    with custom:
        sql = st.text_area("One SELECT statement", "SELECT * FROM pd_by_grade ORDER BY grade")
        if st.button("Run query"):
            try:
                s = duckdb.extract_statements(sql)
                if len(s) != 1 or s[0].type != duckdb.StatementType.SELECT:
                    st.error("Only a single SELECT statement is allowed.")
                else:
                    cur = connect().cursor().execute(sql)
                    cols = [c[0] for c in cur.description]
                    st.dataframe(pd.DataFrame(cur.fetchmany(1000), columns=cols))
            except duckdb.Error as e:
                st.error(str(e))


def modelling():
    st.title("PD modelling")
    st.caption("Logistic regression on resolved loans only (Fully Paid, Charged Off, Default).")
    feats = st.multiselect("Features", NUM + ["purpose"], default=NUM + ["purpose"])
    a, b, c = st.columns(3)
    C = a.select_slider("Regularisation C (lower is stronger)", [0.01, 0.1, 1.0, 10.0], 1.0)
    split = b.radio("Test split", ["Random", "Out-of-time"], horizontal=True)
    rows = c.select_slider("Sample rows", [50000, 100000, 200000, 500000], 100000)
    if st.button("Train model", type="primary") and feats:
        st.session_state.params = (tuple(feats), C, split, rows)
    model, tr, te = current_model()
    feats = list(model.feature_names_in_)
    st.write(f"Train: {len(tr):,} loans. Test: {len(te):,}. Test default rate: {te.y.mean():.1%}")

    coef = pd.DataFrame({
        "feature": model[:-1].get_feature_names_out(),
        "coefficient": model[-1].coef_[0]})
    coef["odds_ratio"] = np.exp(coef.coefficient)
    st.subheader("Coefficients and odds ratios")
    st.caption("Numeric features are standardised, so each ratio is per one standard deviation.")
    st.dataframe(coef, use_container_width=True, hide_index=True)

    low, high = st.slider("Low / high risk PD cut-offs", 0.0, 1.0, (0.10, 0.30))
    band = lambda p: np.select([p < low, p < high], ["Low", "Medium"], "High")
    one, batch = st.tabs(["Single borrower", "Batch CSV"])
    with one:
        x = {}
        for f in feats:
            if f == "purpose":
                x[f] = st.selectbox(f, sorted(tr.purpose.unique()))
            else:
                x[f] = st.number_input(f, value=float(tr[f].median()))
        p = model.predict_proba(pd.DataFrame([x]))[0, 1]
        st.metric("Predicted PD", f"{p:.1%}", str(band(p)), delta_color="off")
    with batch:
        up = st.file_uploader(f"CSV with columns: {', '.join(feats)}", type="csv")
        if up:
            data = pd.read_csv(up)
            if set(feats) <= set(data.columns) and not data[feats].isna().any().any():
                data["pd"] = model.predict_proba(data[feats])[:, 1]
                data["risk"] = band(data["pd"])
                st.dataframe(data)
            else:
                st.error("The file has missing columns or blank values.")


def metrics():
    st.title("Credit risk metrics")
    st.caption("Expected loss = PD × EAD × LGD. EAD is the dataset's ead column.")
    lgd = st.slider("LGD", 0.0, 1.0, 0.60, 0.05)
    dim = st.selectbox("Segment", ["grade", "purpose", "term_months", "risk_band"])
    st.subheader("Historical default rate as PD")
    df = show_query(f"""SELECT {dim},
       AVG(is_default) AS pd,
       SUM(ead) AS ead,
       AVG(is_default) * SUM(ead) * {lgd} AS expected_loss
FROM loanstats_clean
GROUP BY {dim}
ORDER BY expected_loss DESC""")
    st.metric("Total expected loss", f"${df.expected_loss.sum() / 1e9:,.2f}B")
    st.plotly_chart(px.bar(df, x=dim, y="expected_loss"), use_container_width=True)
    if "params" in st.session_state:
        _, _, te = current_model()
        te = te.assign(model_el=te.pd_hat * te.ead * lgd,
                       hist_pd=te[dim].map(df.set_index(dim).pd) if dim in te else np.nan)
        if dim in te:
            st.subheader("Model PD against historical PD (test sample only)")
            st.caption("Historical PD here includes unresolved loans; model PD does not.")
            st.dataframe(te.groupby(dim)[["pd_hat", "hist_pd"]].mean())


def stress():
    st.title("Stress testing")
    model, _, te = current_model()
    feats = list(model.feature_names_in_)
    st.caption("Shocks are applied to the model's test sample. Scenario values are assumptions.")
    defaults = {"Base": (0, 0.0, 0.60), "Moderate": (10, 1.0, 0.65), "Severe": (20, 2.0, 0.75)}
    results = []
    for col, (name, (inc, rate, lgd)) in zip(st.columns(3), defaults.items()):
        with col:
            st.subheader(name)
            inc = st.slider("Income fall %", 0, 50, inc, key=name + "i")
            rate = st.slider("Rate rise, points", 0.0, 5.0, rate, 0.25, key=name + "r")
            mult = st.slider("PD multiplier", 1.0, 3.0, 1.0, 0.1, key=name + "m")
            lgd = st.slider("LGD", 0.0, 1.0, lgd, 0.05, key=name + "l")
        x = te[feats].copy()
        if "annual_income" in x:
            x["annual_income"] *= 1 - inc / 100
        if "interest_rate" in x:
            unit = 0.01 if te.interest_rate.median() < 1 else 1
            x["interest_rate"] += rate * unit
        pds = np.clip(model.predict_proba(x)[:, 1] * mult, 0, 1)
        results.append(pd.DataFrame({"scenario": name, "grade": te.grade,
                                     "el": pds * te.ead * lgd}))
    res = pd.concat(results)
    total = res.groupby("scenario", sort=False).el.sum()
    st.dataframe(pd.DataFrame({"expected_loss": total,
                               "vs_base_pct": (total / total["Base"] - 1) * 100}))
    by = res.groupby(["grade", "scenario"], as_index=False).el.sum()
    st.plotly_chart(px.bar(by, x="grade", y="el", color="scenario", barmode="group",
                           category_orders={"scenario": list(defaults)}),
                    use_container_width=True)


def validation():
    st.title("Model validation")
    model, tr, te = current_model()
    y, p = te.y, te.pd_hat
    fpr, tpr, _ = roc_curve(y, p)
    a, b, c, d = st.columns(4)
    a.metric("Test AUC", f"{roc_auc_score(y, p):.3f}")
    b.metric("Train AUC", f"{roc_auc_score(tr.y, model.predict_proba(tr[list(model.feature_names_in_)])[:, 1]):.3f}")
    c.metric("KS", f"{(tpr - fpr).max():.3f}")
    d.metric("Brier score", f"{brier_score_loss(y, p):.3f}")

    t = st.slider("Classification threshold", 0.05, 0.95, 0.25, 0.01)
    pred = p >= t
    st.write(f"Precision {precision_score(y, pred, zero_division=0):.3f}, "
             f"recall {recall_score(y, pred):.3f}, F1 {f1_score(y, pred):.3f}")
    st.dataframe(pd.DataFrame(confusion_matrix(y, pred),
                              index=["Actual paid", "Actual default"],
                              columns=["Predicted paid", "Predicted default"]))
    st.plotly_chart(px.line(x=fpr, y=tpr, title="ROC curve",
                            labels={"x": "False positive rate", "y": "True positive rate"}))
    cal = te.groupby(pd.qcut(p, 10, duplicates="drop"), observed=True)[["pd_hat", "y"]].mean()
    st.plotly_chart(px.line(cal, x="pd_hat", y="y", markers=True,
                            title="Calibration: actual against predicted default rate by decile")
                    .add_shape(type="line", x0=0, y0=0, x1=0.6, y1=0.6, line_dash="dash"))


if not DB.exists():
    st.error("Put lending_club.duckdb in the same folder as app.py.")
    st.stop()

st.navigation([
    st.Page(portfolio, title="1. Portfolio and SQL explorer"),
    st.Page(modelling, title="2. PD modelling"),
    st.Page(metrics, title="3. Credit risk metrics"),
    st.Page(stress, title="4. Stress testing"),
    st.Page(validation, title="5. Model validation"),
]).run()