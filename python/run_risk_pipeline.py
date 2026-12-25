import subprocess
import sys
scripts = [
    "01_portfolio_risk_drivers.py",
    "02_pd_model_validation.py",
    "03_stress_testing.py",
    "04_stress_segment_analysis.py",
    "05_loss_concentration.py"
]

for script in scripts:
    print("\nRunning:", script)
    #subprocess.run(["python", script])
    subprocess.run([sys.executable, script], check=True)
print("\nRisk Analytics Pipeline Completed")


