# Credit Risk Lab

A credit risk analytics and modelling application built on about 2.26 million LendingClub loans, using DuckDB, SQL, Python, scikit-learn and Streamlit.

It answers four questions a lender cares about: Who is likely to default? How much could we lose? What if conditions worsen? Can we trust the model?

## 1\. Data modelling (SQL, DuckDB)

`loanstats_raw` (2,260,668 rows, 145 columns) → `loanstats_clean` (2,258,953 rows) → subject data marts

| Subject | Tables |
| :---- | :---- |
| Modelling | `model_dataset`, `credit_risk_mart` |
| Portfolio and NPA | `portfolio_risk_snapshot`, `npa_portfolio` |
| Default and exposure | `pd_by_grade`, `risk_distribution_by_grade` |
| Loss | `lgd_assumption`, `expected_loss_by_grade`, `stressed_expected_loss` |
| Return against risk | `interest_income_by_grade`, `risk_adjusted_return_by_grade`, `risk_efficiency_by_grade` |
| Policy | `credit_policy_recommendations` |

## 2\. Python pipeline

| Stage | What it does |
| :---- | :---- |
| Portfolio risk drivers | Default rates by grade, purpose and term |
| PD model and validation | Logistic regression, ROC-AUC, KS |
| Stress testing | Income and interest rate shocks, by grade |
| Loss concentration | Where expected loss is concentrated |
| Risk intelligence | Local LLM (Mistral via Ollama) drafts a risk summary |

## 3\. Application

`app.py` brings the analysis into one Streamlit app with five modules.

---

## 4\. The modules

### 4.1 Portfolio and SQL explorer

**Use:** browse the data marts, group loans by grade, sub-grade, purpose, term, risk band or state, filter by grade, and run your own SELECT queries.

| Variable | Meaning |
| :---- | :---- |
| `loans` | Number of loans |
| `exposure` | Sum of `ead` |
| `default_rate_pct` | Share of loans flagged as default |

**Why it matters:** risk work starts with knowing where the money is and where it goes bad. A segment can have a high default rate but little exposure, or a moderate rate and very large exposure. The second can cost more. Showing the SQL makes every number traceable.

### 4.2 PD modelling

**Use:** choose features, regularisation and test split, train, then score one borrower or a CSV.

| Variable | Meaning | Why it may matter |
| :---- | :---- | :---- |
| `loan_amount` | Amount borrowed | Size of the obligation |
| `interest_rate` | Rate charged | Cost of repayment, and reflects the lender's view of risk |
| `term_months` | Loan length | Longer loans leave more time for things to go wrong |
| `annual_income` | Yearly income | Capacity to repay |
| `dti` | Debt-to-income | How stretched the borrower already is |
| `purpose` | Reason for borrowing | Different uses carry different risk |

Settings: `C` controls regularisation (lower is stronger). Risk cut-offs label borrowers Low, Medium or High without changing the model. The out-of-time split trains on older loans and tests on newer ones.

**Why only resolved loans:** a loan still running has no final outcome. Calling it a non-default would understate risk. The cost is that recent cohorts lean towards loans that closed early.

**Why logistic regression:** it outputs a probability, each coefficient has a direction and an odds ratio, and a credit officer or validator can challenge it. It is a long-standing baseline for credit scorecards. A more complex model should have to beat it by enough to justify being harder to explain.

**Why `grade` is excluded:** it is LendingClub's own risk assessment. `interest_rate` still carries part of that judgement.

### 4.3 Credit risk metrics

**Use:** pick a segment and move the LGD slider.

**Expected Loss \= PD × EAD × LGD**

| Term | Question it answers | In this project |
| :---- | :---- | :---- |
| PD | How likely is default? | Historical default rate, compared with model PD |
| EAD | How much is at risk? | The `ead` column |
| LGD | What share is lost after recoveries? | Assumption, 60% by default |

**Why it matters:** this decomposition is a standard basis for pricing, provisioning and capital. IFRS 9 (Ind AS 109 in India) expected credit loss builds on the same ingredients, adding staging, forward-looking information and discounting. This project does not implement those.

**Why LGD is adjustable:** it was not estimated from recovery data. Expected loss moves in direct proportion to it, so moving LGD from 60% to 75% raises loss by 25%.

### 4.4 Stress testing

**Use:** set Base, Moderate and Severe scenarios and compare losses by grade.

| Variable | Effect |
| :---- | :---- |
| Income fall % | Reduces borrower income before scoring |
| Rate rise | Adds points to the interest rate before scoring |
| PD multiplier | Scales predicted PD directly |
| LGD | Loss severity in that scenario |
| `vs_base_pct` | Change in expected loss against Base |

**Why it matters:** history shows what did happen. Lenders also need to know what could happen. Supervisory exercises such as the US Federal Reserve's CCAR project bank losses and capital under adverse scenarios over several quarters.

**Scope:** this is a simplified sensitivity analysis inspired by that idea, not a CCAR model. It has no macroeconomic variables or time horizon.

### 4.5 Model validation

| Measure | What it tells you | Why a lender cares |
| :---- | :---- | :---- |
| ROC-AUC | How well defaulters are ranked above non-defaulters (0.5 is random) | Ranking drives approval and pricing |
| KS | Largest gap between true and false positive rates | How well good and bad borrowers separate |
| Brier score | Error of predicted probabilities | Loss estimates depend on the PD level, not only the ranking |
| Calibration plot | Predicted against actual default rate | A well ranked but miscalibrated model misstates loss |
| Precision and recall | Trade-off at a chosen threshold | Rejecting good borrowers against accepting bad ones |
| Train against test AUC | Gap suggests overfitting | Performance must hold on unseen loans |

**Why validate separately:** a model should be challenged before it is relied on. Banks treat this as model risk management.

---

## Run it locally

## Run it locally

### 1. Clone the repository

```bash
git clone https://github.com/nayeeemx/CreditRIskDashboard.git
cd CreditRIskDashboard
```

### 2. Download the database

The prebuilt DuckDB database (containing all the project's tables) is hosted separately under [GitHub Releases](https://github.com/nayeeemx/CreditRIskDashboard/releases/tag/v1.0.0).

Run the setup script to download it automatically:

```bash
python3 setup.py
```

This downloads `lending_club.duckdb` into the project directory, alongside `app.py`.

### 3. Create a virtual environment and install dependencies

```bash
python3 -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows PowerShell
# venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
```

### 4. Launch the application

```bash
streamlit run app.py
```

The application will open in your browser.
```

## Limitations

- LGD is assumed, not modelled.  
- `ead` is a simplification and may not reflect balances already repaid.  
- Stress shocks are illustrative.  
- LendingClub is US consumer lending, so results do not transfer directly to other portfolios.
