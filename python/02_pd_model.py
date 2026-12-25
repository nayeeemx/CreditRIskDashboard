import duckdb
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# connect to database
con = duckdb.connect("../lending_club.duckdb")

# load modeling dataset
df = con.execute("""
SELECT
    loan_amount,
    interest_rate,
    term_months,
    annual_income,
    grade,
    is_default
FROM model_dataset
""").df()

# convert categorical grade to numeric
df["grade"] = df["grade"].astype("category").cat.codes

# features and target
X = df[["loan_amount", "interest_rate", "term_months", "annual_income", "grade"]]
y = df["is_default"]

# train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# logistic regression model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# predicted probabilities
pd_predictions = model.predict_proba(X_test)[:,1]

# model performance
auc = roc_auc_score(y_test, pd_predictions)
print("Model AUC:", auc)

# save predictions
predictions_df = X_test.copy()
predictions_df["actual_default"] = y_test
predictions_df["predicted_pd"] = pd_predictions

predictions_df.to_csv("../outputs/pd_predictions.csv", index=False)

# save model coefficients
coefficients = pd.DataFrame({
    "feature": X.columns,
    "coefficient": model.coef_[0]
})

coefficients.to_csv("../outputs/model_coefficients.csv", index=False)

print("PD model outputs saved.")