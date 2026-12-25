import duckdb
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# connect database
con = duckdb.connect("../lending_club.duckdb")

# load data
df = con.execute("""
SELECT *
FROM model_dataset
""").df()

# features
X = df[[
    "loan_amount",
    "interest_rate",
    "term_months",
    "annual_income",
    "ead"
]]

y = df["is_default"]

# keep grade separately for segmentation
grade = df["grade"]

# split
X_train, X_test, y_train, y_test, grade_train, grade_test = train_test_split(
    X, y, grade, test_size=0.3, random_state=42
)

# train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# baseline PD
baseline_pd = model.predict_proba(X_test)[:,1]

# stress scenario
X_stress = X_test.copy()
X_stress["annual_income"] *= 0.8
X_stress["interest_rate"] += 2

stress_pd = model.predict_proba(X_stress)[:,1]

# build dataframe
results = pd.DataFrame({
    "grade": grade_test,
    "ead": X_test["ead"],
    "baseline_pd": baseline_pd,
    "stress_pd": stress_pd
})

# expected loss
results["baseline_loss"] = results["baseline_pd"] * results["ead"]
results["stress_loss"] = results["stress_pd"] * results["ead"]

# aggregate by grade
grade_loss = results.groupby("grade")[[
    "baseline_loss",
    "stress_loss"
]].sum()

grade_loss["loss_increase"] = grade_loss["stress_loss"] - grade_loss["baseline_loss"]

print(grade_loss)

# save output
grade_loss.to_csv("../outputs/stress_loss_by_grade.csv")