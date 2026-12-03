"""
Download the FAA Powerplant Handbook chapters into `data/raw/`, one PDF each.

Run from the repo root in Colab: `!cd repo && python scripts/download_corpus.py`.

The corpus is the whole handbook: 11 chapters, 437 pages, about 200 MB.
Most chapters cover both engine families; Chapter 10, Engine
Maintenance and Operation, is the one the turbofan questions lean on. FAA
handbooks are works of the US federal government, so they are in the public
domain in the US.

The FAA's handbook index now links one combined 215 MB PDF for both
volumes; the per-chapter files below still resolve on faa.gov but aren't
linked from it, so if one starts returning 404, download the combined PDF
and upload the chapter to `data/raw/` by hand as `ch<NN>.pdf`.
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

RAW_DIR = Path("data/raw")

FAA_FILES = "https://www.faa.gov/sites/faa.gov/files/"

# Chapter number -> PDF URL on faa.gov. Checked December 2026.
CHAPTER_URLS: dict[int, str] = {
    1: FAA_FILES + "03_amtp_ch1.pdf",
    2: FAA_FILES + "04_amtp_ch2.pdf",
    3: FAA_FILES + "05_amtp_ch3.pdf",
    4: FAA_FILES + "06_amtp_ch4.pdf",
    5: FAA_FILES + "07_amtp_ch5.pdf",
    6: FAA_FILES + "08_amtp_ch6.pdf",
    7: FAA_FILES + "09_amtp_ch7.pdf",
    8: FAA_FILES + "10_amtp_ch8.pdf",
    9: FAA_FILES + "11_amtp_ch9.pdf",
    10: FAA_FILES + "12_amtp_ch10_0.pdf",
    11: FAA_FILES + "13_amtp_ch11.pdf",
}


def download(raw_dir: Path, overwrite: bool = False) -> list[Path]:
    """Fetch every chapter in CHAPTER_URLS to `raw_dir`. Skips files already there."""
    if not CHAPTER_URLS:
        raise RuntimeError(
            "CHAPTER_URLS is empty. Add the chapter links to "
            "scripts/download_corpus.py, or upload the PDFs to "
            f"{raw_dir}/ by hand as ch<NN>.pdf."
        )
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Loop through each chapter and save it as ch<NN>.pdf.
    saved = []
    for chapter, url in sorted(CHAPTER_URLS.items()):
        pdf_path = raw_dir / f"ch{chapter:02d}.pdf"
        if pdf_path.exists() and not overwrite:
            print(f"have  {pdf_path}")
        else:
            urllib.request.urlretrieve(url, pdf_path)
            print(f"saved {pdf_path}")
        saved.append(pdf_path)
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--overwrite", action="store_true")
    arguments = parser.parse_args()
    download(arguments.raw_dir, arguments.overwrite)


if __name__ == "__main__":
    main()
