#!/usr/bin/env python3
"""
Download the DMSP SSJ precipitating electron and ion CDF files from NASA CDAWeb.

These files are the science-quality release of Redmon et al. (2017), with calibrated
differential fluxes, time-dependent geometric factors, penetrating-radiation background
estimates, uncertainties per sample, and the AACGM ephemeris at 1 s cadence.

CDAWeb covers F16 from 2003 to 2014, and F17 and F18 from 2009 to 2014. A file holds one
satellite-day and is about 14 MB.

Examples:
  python download_ssj_cdf.py --plan download_plan.csv
  python download_ssj_cdf.py --satellites f16 --years 2003 --max-per-year 5
  python download_ssj_cdf.py --satellites f16 f17 f18 --years 2010 2011
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

BASE_URL = "https://cdaweb.gsfc.nasa.gov/pub/data/dmsp/dmsp{sat}/ssj/precipitating-electrons-ions/{year}/"
USER_AGENT = "dmsp-ssj-cdf-downloader/1.0"
COVERAGE = {"f16": (2003, 2014), "f17": (2009, 2014), "f18": (2009, 2014)}


def open_url(url: str, timeout: float, retries: int):
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            return urlopen(Request(url, headers={"User-Agent": USER_AGENT}), timeout=timeout)
        except HTTPError as exc:
            last = exc
            if exc.code not in {429, 500, 502, 503, 504} or attempt == retries:
                raise
        except (TimeoutError, URLError) as exc:
            last = exc
            if attempt == retries:
                raise
        time.sleep(min(2**attempt, 30))
    raise last  # type: ignore[misc]


def date_of(name: str) -> str:
    """Return the date YYYYMMDD of a file name such as
    dmsp-f16_ssj_precipitating-electrons-ions_20031029_v1.1.2.cdf."""
    parts = name.rsplit(".cdf", 1)[0].split("_")
    return parts[-2] if len(parts) >= 2 else ""


def list_year(satellite: str, year: int, timeout: float, retries: int) -> tuple[str, list[str]]:
    url = BASE_URL.format(sat=satellite, year=year)
    with open_url(url, timeout, retries) as response:
        html = response.read().decode("utf-8", "replace")
    names = sorted({m.rsplit("/", 1)[-1] for m in re.findall(r'href="([^"]+\.cdf)"', html)})
    return url, names


def download(url: str, path: Path, timeout: float, retries: int, overwrite: bool) -> str:
    if path.exists() and not overwrite and path.stat().st_size > 0:
        return "skipped"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with open_url(url, timeout, retries) as response, tmp.open("wb") as out:
        expected = response.headers.get("Content-Length")
        written = 0
        while chunk := response.read(1 << 20):
            out.write(chunk)
            written += len(chunk)
    if expected and expected.isdigit() and written != int(expected):
        tmp.unlink(missing_ok=True)
        raise IOError(f"incomplete download: {written} of {expected} bytes")
    tmp.replace(path)
    return "downloaded"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--satellites", nargs="+", default=["f16"], help="f16, f17, f18")
    parser.add_argument("--years", nargs="+", type=int, default=[2003])
    parser.add_argument("--max-per-year", type=int, default=0, help="cap files per satellite-year; 0 = all")
    parser.add_argument("--dates", nargs="+", default=None, metavar="YYYYMMDD",
                        help="fetch exactly these days (see pick_days.py); overrides --max-per-year")
    parser.add_argument("--plan", type=Path, default=None,
                        help="CSV from pick_days.py (satellite,year,date); overrides everything above")
    parser.add_argument("--out-dir", type=Path, default=Path("dmsp_ssj_cdf"))
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="list what would be fetched, download nothing")
    return parser.parse_args()


def build_jobs(args) -> list[tuple[str, int, set[str] | None]]:
    """Return the units of work as (satellite, year, days), with days None for a whole year.

    With --plan, the days come from the CSV written by pick_days.py. Without a plan, every
    requested year is fetched for every requested satellite.
    """
    if args.plan:
        grouped: dict[tuple[str, int], set[str]] = {}
        with Path(args.plan).open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = (row["satellite"].lower(), int(row["year"]))
                grouped.setdefault(key, set()).add(row["date"])
        return [(sat, year, days) for (sat, year), days in sorted(grouped.items())]

    dates = set(args.dates) if args.dates else None
    return [(s.lower(), y, dates) for s in args.satellites for y in args.years]


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    counts = {"downloaded": 0, "skipped": 0, "failed": 0}

    for satellite, year, dates in build_jobs(args):
        if satellite not in COVERAGE:
            print(f"[skip] unknown satellite {satellite}", flush=True)
            continue
        lo, hi = COVERAGE[satellite]
        if not lo <= year <= hi:
            print(f"[skip] {satellite} {year}: outside CDAWeb coverage {lo}-{hi}", flush=True)
            continue
        try:
            url, names = list_year(satellite, year, args.timeout, args.retries)
        except Exception as exc:  # noqa: BLE001 (a failed year does not stop the run)
            print(f"[error] listing {satellite} {year}: {exc}", flush=True)
            counts["failed"] += 1
            continue
        if dates is not None:
            names = [n for n in names if date_of(n) in dates]
        elif args.max_per_year:
            names = names[: args.max_per_year]
        print(f"[{satellite} {year}] {len(names)} files", flush=True)

        for name in names:
            path = args.out_dir / satellite / str(year) / name
            rows.append({"satellite": satellite, "year": year, "file": name, "url": url + name,
                         "local_path": str(path)})
            if args.dry_run:
                continue
            try:
                status = download(url + name, path, args.timeout, args.retries, args.overwrite)
            except Exception as exc:  # noqa: BLE001 (a failed file does not stop the run)
                print(f"[failed] {name}: {exc}", flush=True)
                counts["failed"] += 1
                continue
            counts[status] += 1
            if status == "downloaded":
                print(f"[ok] {name} ({path.stat().st_size/1e6:.1f} MB)", flush=True)

    manifest = args.out_dir / "download_manifest.csv"
    if rows:
        with manifest.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"[manifest] {manifest} ({len(rows)} files)", flush=True)
    print(f"[summary] {counts}", flush=True)
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
