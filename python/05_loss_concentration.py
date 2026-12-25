import duckdb
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# connect database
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

# train PD model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# predicted PD
pd_pred = model.predict_proba(X_test)[:,1]

# build dataframe
results = pd.DataFrame({
    "ead": X_test["ead"],
    "pd": pd_pred
})

# expected loss
results["expected_loss"] = results["pd"] * results["ead"]

# sort by loss
results = results.sort_values("expected_loss", ascending=False)

# cumulative contribution
results["cum_loss"] = results["expected_loss"].cumsum()
results["cum_loss_pct"] = results["cum_loss"] / results["expected_loss"].sum()

results["loan_rank_pct"] = (results.index + 1) / len(results)

# save
results.to_csv("../outputs/loss_concentration_analysis.csv", index=False)

# simple insight
top_20_loss = results[results["loan_rank_pct"] <= 0.2]["expected_loss"].sum()

total_loss = results["expected_loss"].sum()

print("Top 20% loans contribute:", top_20_loss / total_loss)