import duckdb
import pandas as pd

# connect to database
con = duckdb.connect("../lending_club.duckdb")
#print(con.execute("SHOW TABLES").fetchall())
# load model dataset
df = con.execute("""
SELECT * 
FROM model_dataset
""").df()

# overall portfolio default rate
portfolio_pd = df["is_default"].mean()
print("Portfolio Default Rate:", portfolio_pd)

# default rate by credit grade
pd_by_grade = df.groupby("grade")["is_default"].mean()
print("\nDefault Rate by Grade")
print(pd_by_grade)

# default rate by loan purpose
pd_by_purpose = df.groupby("purpose")["is_default"].mean()
print("\nDefault Rate by Purpose")
print(pd_by_purpose)

# default rate by loan term
pd_by_term = df.groupby("term_months")["is_default"].mean()
print("\nDefault Rate by Loan Term")
print(pd_by_term)

# save outputs
pd_by_grade.to_csv("../outputs/pd_by_grade_python.csv")
pd_by_purpose.to_csv("../outputs/pd_by_purpose_python.csv")
pd_by_term.to_csv("../outputs/pd_by_term_python.csv")
