#!/usr/bin/env python3
"""
Choose which DMSP satellite-days to download, stratified per satellite-year over the
maximum Kp of each day.

The days are drawn from the most active band down. Only the days which CDAWeb provides
are offered, and the days already in the dataset manifest are excluded.

Examples:
  python pick_days.py --per-year 10 --out download_plan.csv
  python download_ssj_cdf.py --plan download_plan.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from download_kp import GeomagSeries
from download_ssj_cdf import COVERAGE, date_of, list_year

# Bands of daily maximum Kp as (lower, upper) bounds, most active first.
KP_BANDS = [(6.0, 9.1), (5.0, 6.0), (4.0, 5.0), (3.0, 4.0), (2.0, 3.0), (0.0, 2.0)]


def day_max_kp(series: GeomagSeries, date: str) -> float:
    """Return the highest Kp of a UTC day, or NaN if the day has no Kp coverage."""
    t0 = np.datetime64(f"{date[:4]}-{date[4:6]}-{date[6:8]}T00:00:00", "s").astype(np.int64)
    values = series.kp_at(np.arange(t0, t0 + 86400, 3600.0))
    return float(np.nanmax(values)) if np.isfinite(values).any() else float("nan")


def already_have(dataset_dir: Path) -> set[tuple[str, str]]:
    manifest = dataset_dir / "manifest.csv"
    if not manifest.exists():
        return set()
    with manifest.open("r", newline="", encoding="utf-8") as f:
        return {(row["satellite"].lower(), row["date"]) for row in csv.DictReader(f)}


def pick_for_year(dates: list[str], series: GeomagSeries, n: int,
                  rng: np.random.Generator) -> list[tuple[str, float]]:
    """Pick n days of one year, spread over the bands of maximum Kp, most active band
    first."""
    scored = [(d, day_max_kp(series, d)) for d in dates]
    scored = [(d, k) for d, k in scored if np.isfinite(k)]
    if not scored:
        return []

    per_band = max(1, n // len(KP_BANDS))
    chosen: list[tuple[str, float]] = []
    leftovers: list[tuple[str, float]] = []
    for lo, hi in KP_BANDS:
        band = [(d, k) for d, k in scored if lo <= k < hi]
        rng.shuffle(band)
        chosen.extend(band[:per_band])
        leftovers.extend(band[per_band:])

    # The remaining days are taken from what is left, most active first.
    if len(chosen) < n:
        leftovers.sort(key=lambda p: -p[1])
        chosen.extend(leftovers[: n - len(chosen)])
    return sorted(chosen[:n])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--satellites", nargs="+", default=["f16", "f17", "f18"])
    parser.add_argument("--years", nargs="+", type=int, default=None,
                        help="default: every year CDAWeb covers for each satellite")
    parser.add_argument("--per-year", type=int, default=10, help="days per satellite-year")
    parser.add_argument("--geomag-dir", type=Path, default=Path("dataset/geomag"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"),
                        help="days already in this manifest are excluded")
    parser.add_argument("--out", type=Path, default=None, help="write the plan here as CSV")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--retries", type=int, default=3)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    have = already_have(args.dataset_dir)
    rows: list[dict] = []

    for satellite in [s.lower() for s in args.satellites]:
        if satellite not in COVERAGE:
            print(f"[skip] unknown satellite {satellite}", flush=True)
            continue
        lo, hi = COVERAGE[satellite]
        years = args.years if args.years is not None else list(range(lo, hi + 1))
        for year in years:
            if not lo <= year <= hi:
                continue
            try:
                series = GeomagSeries.load(args.geomag_dir, years=[year])
            except FileNotFoundError:
                print(f"[skip] {satellite} {year}: no Kp on disk; run download_kp.py --years {year}",
                      flush=True)
                continue
            try:
                _, names = list_year(satellite, year, args.timeout, args.retries)
            except Exception as exc:  # noqa: BLE001 (a failed year does not stop the run)
                print(f"[error] listing {satellite} {year}: {exc}", flush=True)
                continue

            available = sorted({date_of(n) for n in names} - {""})
            candidates = [d for d in available if (satellite, d) not in have]
            picked = pick_for_year(candidates, series, args.per_year, rng)
            for date, kp in picked:
                rows.append({"satellite": satellite, "year": year, "date": date,
                             "day_max_kp": round(kp, 1)})
            kps = [k for _, k in picked]
            print(f"[{satellite} {year}] {len(available)} available, {len(candidates)} new, "
                  f"picked {len(picked)}  max-Kp {min(kps):.1f}-{max(kps):.1f}"
                  if picked else f"[{satellite} {year}] nothing picked", flush=True)

    if not rows:
        print("[summary] nothing to download", flush=True)
        return 0

    kps = np.array([r["day_max_kp"] for r in rows])
    print(f"\n[summary] {len(rows)} satellite-days, "
          f"~{len(rows) * 17 / 1000:.1f} GB of CDF, ~{len(rows) * 3.7 / 1000:.2f} GB of npz")
    print(f"{'max Kp band':>14} {'days':>6}")
    for lo_k, hi_k in reversed(KP_BANDS):
        n = int(((kps >= lo_k) & (kps < hi_k)).sum())
        print(f"{lo_k:>6.0f}-{hi_k:<7.1f} {n:>6}")

    if args.out:
        with args.out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\n[plan] {args.out}", flush=True)
        print("Download it with, per satellite and year:", flush=True)
        print("  python download_ssj_cdf.py --satellites <sat> --years <year> --dates <days>",
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
