from __future__ import annotations

import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"

BASE_RAW_URL = (
    "https://raw.githubusercontent.com/CrosswaveOmega/helldiversplanettable/master"
)

HEADERS = {
    "User-Agent": "COMP0123-Network-Science-Research",
    "X-Super-Client": "COMP0123-Network-Science-Research",
    "X-Super-Contact": "ucl-comp0123-coursework",
}

TARGETS = [
    {
        "name": "gstates.json",
        "url": f"{BASE_RAW_URL}/src/data/gstates.json",
        "source": "CrosswaveOmega/helldiversplanettable",
    },
    {
        "name": "historydata.json",
        "url": f"{BASE_RAW_URL}/src/data/historydata.json",
        "source": "CrosswaveOmega/helldiversplanettable",
    },
    {
        "name": "resort.json",
        "url": f"{BASE_RAW_URL}/src/data/resort.json",
        "source": "CrosswaveOmega/helldiversplanettable",
    },
    {
        "name": "planets_api_v1.json",
        "url": "https://api.helldivers2.dev/api/v1/planets",
        "source": "api.helldivers2.dev",
    },
]


def download_file(url: str, dest: Path) -> tuple[int, str]:
    """Stream url to dest and return (size_bytes, sha256_hex_upper)."""
    req = urllib.request.Request(url, headers=HEADERS)
    hasher = hashlib.sha256()
    size = 0
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as fh:
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            fh.write(chunk)
            hasher.update(chunk)
            size += len(chunk)
    return size, hasher.hexdigest().upper()


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest_entries = []

    for target in TARGETS:
        out_path = RAW_DIR / target["name"]
        print(f"Downloading {target['name']} from {target['url']}...")
        size_bytes, sha256_hex = download_file(target["url"], out_path)
        manifest_entries.append(
            {
                "filename": target["name"],
                "source": target["source"],
                "url": target["url"],
                "size_bytes": size_bytes,
                "sha256": sha256_hex,
            }
        )
        print(f"  Saved ({size_bytes} bytes, SHA256: {sha256_hex[:12]}...)")

    manifest = {
        "downloaded_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files": manifest_entries,
    }

    manifest_path = RAW_DIR / "download_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote manifest to {manifest_path}")


if __name__ == "__main__":
    main()
