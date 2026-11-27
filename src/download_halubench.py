"""Download HaluBench (PatronusAI), a faithfulness benchmark built from six source datasets."""
import pathlib
import shutil

from huggingface_hub import hf_hub_download, list_repo_files

out = pathlib.Path("data/raw")
files = [f for f in list_repo_files("PatronusAI/HaluBench", repo_type="dataset") if f.endswith((".parquet", ".md"))]
print(files)
for filename in files:
    path = hf_hub_download("PatronusAI/HaluBench", filename, repo_type="dataset")
    shutil.copy(path, out / ("HaluBench__" + filename.replace("/", "_")))
