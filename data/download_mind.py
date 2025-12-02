"""
MIND dataset downloader.

Downloads the MIND-small dataset from Microsoft's public blob storage,
extracts it, and verifies file integrity.

Usage:
    python -m data.download_mind --size small --output data/mind
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import zipfile
from pathlib import Path

import httpx
from tqdm import tqdm

# Microsoft MIND dataset URLs
MIND_URLS = {
    "small": {
        "train": "https://mind201910small.blob.core.windows.net/release/MINDsmall_train.zip",
        "dev": "https://mind201910small.blob.core.windows.net/release/MINDsmall_dev.zip",
    },
    "large": {
        "train": "https://mind201910small.blob.core.windows.net/release/MINDlarge_train.zip",
        "dev": "https://mind201910small.blob.core.windows.net/release/MINDlarge_dev.zip",
        "test": "https://mind201910small.blob.core.windows.net/release/MINDlarge_test.zip",
    },
}

EXPECTED_FILES = {
    "train": ["news.tsv", "behaviors.tsv", "entity_embedding.vec", "relation_embedding.vec"],
    "dev": ["news.tsv", "behaviors.tsv", "entity_embedding.vec", "relation_embedding.vec"],
}


def download_file(url: str, dest: Path, chunk_size: int = 8192) -> Path:
    """Download a file with progress bar."""
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists():
        print(f"  ✓ Already downloaded: {dest.name}")
        return dest

    print(f"  ↓ Downloading: {url}")
    with httpx.stream("GET", url, follow_redirects=True, timeout=300) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))

        with open(dest, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest.name
        ) as pbar:
            for chunk in response.iter_bytes(chunk_size=chunk_size):
                f.write(chunk)
                pbar.update(len(chunk))

    return dest


def extract_zip(zip_path: Path, extract_to: Path) -> None:
    """Extract a zip file to a directory."""
    print(f"  📦 Extracting: {zip_path.name} → {extract_to}")
    extract_to.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_to)


def verify_dataset(data_dir: Path, split: str) -> bool:
    """Verify that expected files exist after extraction."""
    split_dir = data_dir / split
    missing = []
    for fname in EXPECTED_FILES.get(split, []):
        if not (split_dir / fname).exists():
            missing.append(fname)

    if missing:
        print(f"  ✗ Missing files in {split}: {missing}")
        return False

    # Print file sizes
    for fname in EXPECTED_FILES.get(split, []):
        fpath = split_dir / fname
        size_mb = fpath.stat().st_size / (1024 * 1024)
        print(f"    {fname}: {size_mb:.1f} MB")

    return True


def download_mind(
    size: str = "small",
    output_dir: str = "data/mind",
    keep_zip: bool = False,
) -> Path:
    """Download and extract the MIND dataset.

    Args:
        size: 'small' or 'large'
        output_dir: Directory to save the dataset
        keep_zip: Whether to keep the zip files after extraction

    Returns:
        Path to the extracted dataset directory
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    urls = MIND_URLS.get(size)
    if not urls:
        raise ValueError(f"Unknown dataset size: {size}. Expected 'small' or 'large'")

    print(f"📰 Downloading MIND-{size} dataset to {output_path}")
    print("=" * 60)

    for split, url in urls.items():
        print(f"\n{'─' * 40}")
        print(f"Split: {split}")

        # Check if already extracted
        split_dir = output_path / split
        if split_dir.exists() and verify_dataset(output_path, split):
            print(f"  ✓ Split '{split}' already extracted and verified")
            continue

        # Download
        zip_path = output_path / f"MIND{size}_{split}.zip"
        download_file(url, zip_path)

        # Extract
        extract_zip(zip_path, split_dir)

        # Verify
        if not verify_dataset(output_path, split):
            raise RuntimeError(f"Dataset verification failed for {split}")

        # Cleanup
        if not keep_zip and zip_path.exists():
            zip_path.unlink()
            print(f"  🗑 Removed: {zip_path.name}")

    print(f"\n{'=' * 60}")
    print(f"✅ MIND-{size} dataset ready at: {output_path}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the MIND dataset")
    parser.add_argument(
        "--size",
        choices=["small", "large"],
        default="small",
        help="Dataset size (default: small)",
    )
    parser.add_argument(
        "--output",
        default="data/mind",
        help="Output directory (default: data/mind)",
    )
    parser.add_argument(
        "--keep-zip",
        action="store_true",
        help="Keep zip files after extraction",
    )
    args = parser.parse_args()
    download_mind(size=args.size, output_dir=args.output, keep_zip=args.keep_zip)


if __name__ == "__main__":
    main()
