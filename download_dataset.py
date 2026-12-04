"""Download and verify the Nasdaq-hosted legacy ITCH sample."""

from __future__ import annotations

import hashlib
import urllib.request
import zipfile
from pathlib import Path

DATA_URL = "https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/S010303-v2.zip"
EXPECTED_SHA256 = "EB67A239CF09B7DE1843F6B0EDE3C473616CC5CAC777B293BBE15608BF51794D"
ARCHIVE_PATH = Path(__file__).resolve().parent / "data" / "raw" / "nasdaq_itch1_20030103.zip"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def main() -> None:
    ARCHIVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    if ARCHIVE_PATH.exists():
        actual_hash = sha256_file(ARCHIVE_PATH)
        if actual_hash != EXPECTED_SHA256:
            raise RuntimeError(
                f"Existing archive SHA-256 mismatch: expected {EXPECTED_SHA256}, got {actual_hash}."
            )
        print(f"Verified existing Nasdaq archive: {ARCHIVE_PATH}")
        return

    temporary_path = ARCHIVE_PATH.with_suffix(ARCHIVE_PATH.suffix + ".download")
    request = urllib.request.Request(
        DATA_URL,
        headers={"User-Agent": "LatencyAwareLOBResearch/1.0"},
    )
    try:
        digest = hashlib.sha256()
        with urllib.request.urlopen(request, timeout=60) as response:
            with temporary_path.open("wb") as target:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    target.write(chunk)
                    digest.update(chunk)
        actual_hash = digest.hexdigest().upper()
        if actual_hash != EXPECTED_SHA256:
            raise RuntimeError(
                f"Downloaded archive SHA-256 mismatch: expected {EXPECTED_SHA256}, got {actual_hash}."
            )
        with zipfile.ZipFile(temporary_path) as archive:
            if archive.testzip() is not None:
                raise RuntimeError("Downloaded Nasdaq archive failed its ZIP CRC check.")
            if len([name for name in archive.namelist() if name.endswith(".txt")]) != 1:
                raise RuntimeError("Expected one ASCII message file in Nasdaq archive.")
        temporary_path.replace(ARCHIVE_PATH)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    print(f"Downloaded and verified Nasdaq archive: {ARCHIVE_PATH}")


if __name__ == "__main__":
    main()
