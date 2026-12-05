"""Download the monthly IBB hourly transport CSV files via the CKAN API.

Usage:
    python -m src.download            # all 60 months
    python -m src.download 2020-01    # only one month (for testing)
"""
import sys
import time
from pathlib import Path

import requests

API_URL = "https://data.ibb.gov.tr/api/3/action/package_show"
DATASET_ID = "hourly-public-transport-data-set"
RAW_DIR = Path("data/raw")

# Month names in resource titles -> month number
MONTHS = {
    "Ocak": 1, "Şubat": 2, "Mart": 3, "Nisan": 4, "Mayıs": 5, "Haziran": 6,
    "Temmuz": 7, "Ağustos": 8, "Eylül": 9, "Ekim": 10, "Kasım": 11, "Aralık": 12,
}


def list_resources():
    """Return {'2020-01': (url, size_in_bytes), ...} read from the resource titles."""
    resp = requests.get(API_URL, params={"id": DATASET_ID}, timeout=60)
    resp.raise_for_status()
    result = {}
    for res in resp.json()["result"]["resources"]:
        # Title looks like "Ocak 2020 Toplu Ulaşım Verisi"
        month_name, year = res["name"].split()[:2]
        key = f"{year}-{MONTHS[month_name]:02d}"
        result[key] = (res["url"], res.get("size") or 0)
    return dict(sorted(result.items()))


def download_file(url, target, retries=3):
    """Stream a file to disk; write to .part first so broken downloads are not kept.

    The connection sometimes breaks in the middle of a 1 GB file, so we retry.
    """
    part = target.with_suffix(".part")
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=120) as resp:
                resp.raise_for_status()
                expected = int(resp.headers.get("Content-Length", 0))
                with open(part, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        f.write(chunk)
            if expected and part.stat().st_size != expected:
                raise IOError(f"size mismatch: {part.stat().st_size} of {expected} bytes")
            part.rename(target)
            return
        except (requests.RequestException, IOError) as err:
            print(f"  attempt {attempt}/{retries} failed: {err}", flush=True)
            time.sleep(5 * attempt)
    part.unlink(missing_ok=True)
    raise RuntimeError(f"could not download {url}")


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else None
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    resources = list_resources()
    print(f"Found {len(resources)} monthly files, {min(resources)} .. {max(resources)}")

    for key, (url, size) in resources.items():
        if only and key != only:
            continue
        if size < 1000:
            # IBB published header-only files for 2024-11 and 2024-12.
            print(f"{key}: source file is empty ({size} bytes), skipping")
            continue
        target = RAW_DIR / f"rail_{key.replace('-', '_')}.csv"
        if target.exists():
            print(f"{key}: already downloaded, skipping")
            continue
        print(f"{key}: downloading ...", flush=True)
        download_file(url, target)
        print(f"{key}: done ({target.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
