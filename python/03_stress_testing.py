import duckdb
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# connect to database
con = duckdb.connect("../lending_club.duckdb")

# load dataset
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

# split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# baseline PD
baseline_pd = model.predict_proba(X_test)[:,1]

# ---------- STRESS SCENARIO ----------

X_stress = X_test.copy()

# recession assumptions
X_stress["annual_income"] = X_stress["annual_income"] * 0.8
X_stress["interest_rate"] = X_stress["interest_rate"] + 2

# stressed PD
stress_pd = model.predict_proba(X_stress)[:,1]

# ---------- PORTFOLIO LOSS ----------

ead = X_test["ead"]

baseline_expected_loss = (baseline_pd * ead).sum()
stress_expected_loss = (stress_pd * ead).sum()

print("Baseline Portfolio Expected Loss:", baseline_expected_loss)
print("Stress Scenario Expected Loss:", stress_expected_loss)

loss_increase = stress_expected_loss - baseline_expected_loss

print("Increase in Expected Loss:", loss_increase)

# save results

results = pd.DataFrame({
    "baseline_pd": baseline_pd,
    "stress_pd": stress_pd,
    "ead": ead
})

results.to_csv("../outputs/stress_test_results.csv", index=False)