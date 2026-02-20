#!/usr/bin/env python3


import os
import time
import argparse
import requests
from tqdm import tqdm

BASE_URL = "https://zenodo.org/records/6299967/files"
DATA_DIR = "dataset/raw"

FILENAMES = [
    "ch3_data.7z",
    "ch11_data.7z",
    "ch14_data.7z",
    "ORIENT-M_model.zip",
]


COOLDOWN_BETWEEN_FILES = 1        
MAX_RETRIES = 5
BACKOFF_BASE = 30                  

HEADERS = {
    "User-Agent": "VanAllenProbeDownloader/1.0 (research use)"
}


def download_file(filename: str) -> bool:
    url = f"{BASE_URL}/{filename}"
    final_path = os.path.join(DATA_DIR, filename)
    part_path = final_path + ".part"

    if os.path.exists(final_path):
        print(f"✓ Skipping {filename} (already exists)")
        return True

    os.makedirs(DATA_DIR, exist_ok=True)

    attempt = 0
    while attempt < MAX_RETRIES:
        attempt += 1

        try:
            headers = HEADERS.copy()
            downloaded = 0

            if os.path.exists(part_path):
                downloaded = os.path.getsize(part_path)
                headers["Range"] = f"bytes={downloaded}-"

            with requests.get(url, stream=True, headers=headers, timeout=60) as r:
                if r.status_code == 429:
                    retry_after = r.headers.get("Retry-After")
                    wait = int(retry_after) if retry_after else min(300, BACKOFF_BASE * attempt)
                    print(f"⚠ 429 Too Many Requests — waiting {wait}s")
                    time.sleep(wait)
                    continue

                r.raise_for_status()

                total = int(r.headers.get("Content-Length", 0)) + downloaded
                mode = "ab" if downloaded else "wb"

                with open(part_path, mode) as f, tqdm(
                    total=total,
                    initial=downloaded,
                    unit="B",
                    unit_scale=True,
                    desc=filename,
                ) as pbar:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))

            os.rename(part_path, final_path)
            print(f"✓ Downloaded {filename}")

            print(f"⏳ Cooling down for {COOLDOWN_BETWEEN_FILES}s...\n")
            time.sleep(COOLDOWN_BETWEEN_FILES)
            return True

        except KeyboardInterrupt:
            print("\n✋ Interrupted by user — progress saved.")
            return False

        except Exception as e:
            wait = min(300, BACKOFF_BASE * attempt)
            print(f"⚠ Attempt {attempt}/{MAX_RETRIES} failed: {e}")
            print(f"⏳ Waiting {wait}s before retry...")
            time.sleep(wait)

    print(f"✗ Failed to download {filename}")
    return False


def main():
    parser = argparse.ArgumentParser(description="Download Van Allen Probe data from Zenodo")
    parser.add_argument(
        "-i",
        "--file-index",
        type=int,
        default=None,
        help="Download only a specific file index (0–4)",
    )
    args = parser.parse_args()

    if args.file_index is not None:
        filename = FILENAMES[args.file_index]
        download_file(filename)
    else:
        print(f"Downloading {len(FILENAMES)} files sequentially\n")
        for fname in FILENAMES:
            if not download_file(fname):
                break


if __name__ == "__main__":
    main()
