"""Download all wimhf-data datasets from HuggingFace, skipping prism."""

from huggingface_hub import hf_hub_download
import shutil
import os

REPO_ID = "rmovva/wimhf-data"
REPO_TYPE = "dataset"
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

FILES = [
    "data/chatbot_arena.json",
    "data/community_alignment.json",
    "data/hh_rlhf.json",
    "data/pku.json",
    "data/reddit.json",
    "data/tulu.json",
]

os.makedirs(DATA_DIR, exist_ok=True)

for repo_path in FILES:
    name = os.path.basename(repo_path)           # e.g. chatbot_arena.json
    dataset_name = os.path.splitext(name)[0]     # e.g. chatbot_arena
    subdir = os.path.join(DATA_DIR, dataset_name)
    dest = os.path.join(subdir, name)

    if os.path.exists(dest):
        print(f"[skip] {name} already exists")
        continue

    os.makedirs(subdir, exist_ok=True)
    print(f"[download] {name} ...")
    tmp = hf_hub_download(repo_id=REPO_ID, filename=repo_path, repo_type=REPO_TYPE)
    shutil.copy(tmp, dest)
    print(f"[ok] saved to {dest}")

print("Done.")
