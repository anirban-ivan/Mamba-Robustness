# Paste this into the FIRST cell of the Kaggle notebook (Internet must be ON).
# The repo is public, so no token or secret is needed.
import os
import subprocess

GITHUB_USER_REPO = "YOUR_USER/YOUR_REPO"   # <- edit this one line
BRANCH = "main"
WORK = "/kaggle/working"

url = f"https://github.com/{GITHUB_USER_REPO}.git"

os.chdir(WORK)
if not os.path.isdir("repo"):
    subprocess.run(["git", "clone", "--branch", BRANCH, url, "repo"], check=True)  # first time: download code
else:
    subprocess.run(["git", "-C", "repo", "pull", "origin", BRANCH], check=True)    # later: get your latest edits
os.chdir("repo")

# torch is already installed on Kaggle; this installs the rest
subprocess.run(["pip", "install", "-q", "-r", "requirements.txt"], check=True)

# Version 1 (Stage 0), run these in the next cells:
#   !python scripts/stage0_check.py
#   !bash scripts/stage0_vmamba.sh
