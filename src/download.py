"""Download JudgeBench and ProofWriter into data/raw."""

import pathlib
import shutil

from huggingface_hub import hf_hub_download

FILES = [
    ("ScalerLab/JudgeBench", "data/claude-00000-of-00001.jsonl"),
    ("ScalerLab/JudgeBench", "data/gpt-00000-of-00001.jsonl"),
    ("ScalerLab/JudgeBench", "README.md"),
    ("tasksource/proofwriter", "data/test-00000-of-00001-3e27b013c60e12d8.parquet"),
    ("tasksource/proofwriter", "README.md"),
]

if __name__ == "__main__":
    out = pathlib.Path("data/raw")
    out.mkdir(parents=True, exist_ok=True)
    for repo, filename in FILES:
        path = hf_hub_download(repo, filename, repo_type="dataset")
        destination = out / f"{repo.split('/')[1]}__{filename.split('/')[-1]}"
        shutil.copy(path, destination)
        print(destination, destination.stat().st_size)
