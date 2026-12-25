from pathlib import Path
from urllib.request import urlretrieve
import sys

DB = Path(__file__).with_name("lending_club.duckdb")

URL = (
    "https://github.com/nayeeemx/CreditRIskDashboard/"
    "releases/download/v1.0.0/lending_club.duckdb"
)

if DB.exists() and DB.stat().st_size > 100_000_000:
    print("Database already exists. Setup complete.")
    sys.exit(0)

print("Downloading Credit Risk Dashboard database (approximately 439 MB)...")

try:
    urlretrieve(URL, DB)
    print("Database downloaded successfully.")
except Exception as e:
    if DB.exists():
        DB.unlink()
    print(f"Download failed: {e}")
    sys.exit(1)
