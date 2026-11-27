"""Download the source benchmarks' ground truth, to audit JudgeBench labels."""
import pathlib
import shutil

from huggingface_hub import hf_hub_download, list_repo_files

out = pathlib.Path("data/raw/sources")
out.mkdir(parents=True, exist_ok=True)
for repo in ("TIGER-Lab/MMLU-Pro", "livebench/math", "livebench/reasoning"):
    files = [f for f in list_repo_files(repo, repo_type="dataset") if f.endswith(".parquet") and "validation" not in f]
    print(repo, files)
    for filename in files:
        path = hf_hub_download(repo, filename, repo_type="dataset")
        shutil.copy(path, out / (repo.replace("/", "__") + "__" + filename.replace("/", "_")))
