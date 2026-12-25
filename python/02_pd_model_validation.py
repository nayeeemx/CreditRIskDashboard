import duckdb
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, roc_auc_score

# connect to duckdb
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

# target
y = df["is_default"]

# train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# predicted probability
y_pred_prob = model.predict_proba(X_test)[:,1]

# AUC
auc = roc_auc_score(y_test, y_pred_prob)
print("AUC:", auc)

# ROC curve
fpr, tpr, thresholds = roc_curve(y_test, y_pred_prob)

plt.plot(fpr, tpr)
plt.plot([0,1],[0,1])
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")

plt.savefig("../outputs/roc_curve.png")

# KS statistic
ks = max(tpr - fpr)
print("KS Statistic:", ks)

with open("../outputs/ks_statistic.txt","w") as f:
    f.write(str(ks))

# coefficients
coef = pd.DataFrame({
    "feature": X.columns,
    "coefficient": model.coef_[0]
})

coef.to_csv("../outputs/model_coefficients.csv", index=False)