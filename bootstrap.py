"""Fetch an immutable source checkout without installing the RL stack."""
from pathlib import Path
import subprocess

REV = "77e0a549bfaabc0b6c5803cbbadb8c935c454c71"
ROOT = Path(__file__).resolve().parent / ".upstream"

if __name__ == "__main__":
    if not ROOT.exists():
        subprocess.run(["git", "init", str(ROOT)], check=True)
    git = ["git", "-C", str(ROOT)]
    if not (ROOT / "reinforcetactics").exists():
        subprocess.run(git + ["fetch", "--depth=1", "https://github.com/kuds/reinforce-tactics", REV], check=True)
        subprocess.run(git + ["checkout", "--detach", REV], check=True)
    if subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip() != REV:
        raise SystemExit("Unexpected .upstream revision")
