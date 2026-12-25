import pandas as pd
import ollama

# -----------------------------
# Load pipeline outputs
# -----------------------------

stress_results = pd.read_csv("../outputs/stress_test_results.csv")
stress_grade = pd.read_csv("../outputs/stress_loss_by_grade.csv")
concentration = pd.read_csv("../outputs/loss_concentration_analysis.csv")

with open("../outputs/ks_statistic.txt") as f:
    ks = float(f.read().strip())

# -----------------------------
# Extract key metrics
# -----------------------------

baseline_pd = stress_results["baseline_pd"].iloc[0]
stress_pd = stress_results["stress_pd"].iloc[0]
ead = stress_results["ead"].iloc[0]

top_grades = (
    stress_grade
    .sort_values("stress_loss", ascending=False)
    .head(3)["grade"]
    .tolist()
)

top20_loss = concentration[concentration["loan_rank_pct"] <= 0.2]["cum_loss_pct"].max()

auc = 0.68

# -----------------------------
# Build prompt for AI
# -----------------------------

prompt = f"""
You are a senior credit risk strategist at a bank.

Analyze the following portfolio risk metrics and produce a structured
portfolio risk intelligence report.

PORTFOLIO METRICS

Baseline PD: {baseline_pd}
Stress PD: {stress_pd}
Exposure at Default (EAD): {ead}

Top grades driving stress losses: {top_grades}

Loss concentration:
Top 20% loans generate {top20_loss*100:.2f}% of total expected loss.

MODEL DIAGNOSTICS
AUC: {auc}
KS Statistic: {ks}

Perform the following analysis:

1. Determine overall portfolio risk level (Low / Moderate / High)
2. Identify the key risk drivers in the portfolio
3. Evaluate stress sensitivity
4. Evaluate loss concentration risk
5. Assess model reliability

Then generate TWO realistic macroeconomic stress scenarios that could
impact this portfolio. For each scenario describe:

• macroeconomic shock
• borrower impact
• expected credit risk impact

Finally recommend practical risk management actions.

Return output in structured sections:

PORTFOLIO RISK LEVEL
KEY RISK DRIVERS
STRESS SENSITIVITY
LOSS CONCENTRATION
MODEL QUALITY
AI GENERATED STRESS SCENARIOS
RISK MANAGEMENT RECOMMENDATIONS
"""

# -----------------------------
# Send prompt to Mistral
# -----------------------------

response = ollama.chat(
    model="mistral",
    messages=[{"role": "user", "content": prompt}]
)

report = response["message"]["content"]

print(report)

# -----------------------------
# Save output
# -----------------------------

with open("../outputs/portfolio_risk_report.txt", "w") as f:
    f.write(report)