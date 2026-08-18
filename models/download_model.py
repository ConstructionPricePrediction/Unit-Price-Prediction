from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import hf_hub_download

MODELS_DIR = Path(os.environ.get("MODELS_DIR", Path(__file__).resolve().parent))

DEFAULT_REPO = "ggml-org/gemma-3n-E2B-it-GGUF"
DEFAULT_FILENAME = "gemma-3n-E2B-it-Q8_0.gguf"


def download(repo_id: str, filename: str) -> Path:
    local_dir = MODELS_DIR / repo_id.split("/")[-1]
    print(f"Downloading {repo_id}/{filename} -> {local_dir}")
    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=local_dir,
    )
    result = Path(downloaded)
    print(f"Done: {result}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the GGUF language model.")
    parser.add_argument("--repo-id", default=DEFAULT_REPO)
    parser.add_argument("--filename", default=DEFAULT_FILENAME)
    args = parser.parse_args()
    download(args.repo_id, args.filename)


if __name__ == "__main__":
    main()
