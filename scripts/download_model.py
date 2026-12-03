"""Download HuggingFace models/tokenizers into /data using HF_ENDPOINT mirror."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download HF repo snapshot cleanly into /data.")
    parser.add_argument("--repo-id", required=True, help="HuggingFace repo id, e.g. Qwen/Qwen2.5-Coder-3B-Instruct")
    parser.add_argument("--local-dir", required=True, help="Target directory under /data.")
    parser.add_argument("--cache-dir", default="./workspace/cache/hf")
    parser.add_argument("--endpoint", default="https://hf-mirror.com")
    parser.add_argument("--tokenizer-only", action="store_true", help="Download only tokenizer and config files.")
    args = parser.parse_args()

    os.environ["HF_ENDPOINT"] = args.endpoint
    os.environ["HF_HOME"] = args.cache_dir
    Path(args.local_dir).mkdir(parents=True, exist_ok=True)

    from huggingface_hub import snapshot_download

    allow_patterns = (
        ["tokenizer*", "vocab.json", "merges.txt", "config.json", "generation_config.json", "special_tokens_map.json"]
        if args.tokenizer_only
        else None
    )

    out = snapshot_download(
        repo_id=args.repo_id,
        local_dir=args.local_dir,
        cache_dir=args.cache_dir,
        allow_patterns=allow_patterns,
    )
    print(f"[DONE] Downloaded {args.repo_id} -> {out}")


if __name__ == "__main__":
    main()
