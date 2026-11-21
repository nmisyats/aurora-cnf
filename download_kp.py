#!/usr/bin/env python3
"""
Download the NASA/GSFC OMNI2 hourly geomagnetic (Kp) indices from CDAWeb.

OMNI2 is on the same CDAWeb server as the SSJ files and stores Kp, ap, AE, AL, AU,
Dst, F10.7 and PC(N). Its Kp is republished from GFZ (DOI 10.5880/Kp.0001).

The output holds one file per year under dataset/geomag/:

    dataset/geomag/omni2_2003.npz
    dataset/geomag/omni2_2008.npz
    dataset/geomag/manifest.csv
    dataset/geomag/README.json

The values are stored on the native hourly OMNI grid over the full UTC year. Kp is
natively 3-hourly and OMNI repeats it over each hour.

The encoding of the files follow the following:
  - KP is stored as Kp*10 in an integer (90 -> 9.0, 47 -> 4.7).
  - The fill values differ per variable (KP 99, AE 9999, DST 99999). Every fill value
    lies outside the VALIDMIN/VALIDMAX range of its variable; the masking uses
    these attributes and is cross-checked against FILLVAL.
  - The indices are stored as rVariables, and cdf_info().zVariables is empty.

Examples:
  python download_kp.py # years found in dataset/manifest.csv
  python download_kp.py --years 2003 2008 2014
  python download_kp.py --dry-run
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from download_ssj_cdf import download  # download with retries, skipped when the file exists

OMNI_URL = ("https://cdaweb.gsfc.nasa.gov/pub/data/omni/omni_cdaweb/hourly/"
            "{year}/omni2_h0_mrg1hr_{year}{stamp}_v01.cdf")
HALF_YEAR_STAMPS = ("0101", "0701")  # OMNI2 hourly provides two six-month files per year
COVERAGE = (1963, 2026)  # OMNI2 hourly starts in 1963, and the upper bound only catches typing errors
SECONDS_PER_HOUR = 3600.0

# npz key -> (OMNI variable name, expected FILLVAL, scale applied to the stored values).
# The scale is 0.1 for KP only, since the file holds Kp*10 as an integer.
VARIABLES: dict[str, tuple[str, float, float]] = {
    "kp": ("KP", 99, 0.1),
    "ap": ("AP_INDEX", 999, 1.0),
    "ae": ("AE", 9999, 1.0),
    "al": ("AL_INDEX", 99999, 1.0),
    "au": ("AU_INDEX", 99999, 1.0),
    "dst": ("DST", 99999, 1.0),
    "f107": ("F10_INDEX", 999.9, 1.0),
    "pc_n": ("PC_N_INDEX", 999.9, 1.0),
}

# 2003-10-29 is the Halloween storm. A correct decoding reproduces these values, which
# are checked automatically when the year 2003 is built.
HALLOWEEN_DATE = "2003-10-29"
HALLOWEEN_REFERENCE = {"kp_max": 9.0, "ae_max": 2241.0, "dst_min": -350.0}


def year_hour_grid(year: int) -> np.ndarray:
    """Return the Unix time of every whole hour of a UTC year (8760 hours, or 8784 in a
    leap year)."""
    start = np.datetime64(f"{year}-01-01T00:00:00", "s").astype(np.int64)
    end = np.datetime64(f"{year + 1}-01-01T00:00:00", "s").astype(np.int64)
    return np.arange(start, end, int(SECONDS_PER_HOUR), dtype=np.int64).astype(np.float64)


def read_omni_half(path: Path) -> dict[str, np.ndarray]:
    """Read one six-month OMNI2 file into Unix times and float arrays, with NaN for the
    missing values."""
    import cdflib

    cdf = cdflib.CDF(str(path))
    info = cdf.cdf_info()
    names = set(info.rVariables) | set(info.zVariables)  # the indices are stored as rVariables

    epoch = cdf.varget("Epoch")
    time_unix_s = cdflib.cdfepoch.to_datetime(epoch).astype("datetime64[ns]").astype(np.int64) / 1e9

    out: dict[str, np.ndarray] = {"time_unix_s": time_unix_s.astype(np.float64)}
    for key, (var, expected_fill, scale) in VARIABLES.items():
        if var not in names:
            raise ValueError(f"{path.name}: expected variable {var} is absent")
        raw = np.asarray(cdf.varget(var), dtype=np.float64)
        attrs = cdf.varattsget(var)
        fill = float(attrs["FILLVAL"])
        if not np.isclose(fill, expected_fill, rtol=1e-6):
            raise ValueError(f"{path.name}: {var} FILLVAL is {fill}, expected {expected_fill}")
        lo, hi = float(attrs["VALIDMIN"]), float(attrs["VALIDMAX"])
        if lo <= fill <= hi:
            raise ValueError(f"{path.name}: {var} FILLVAL {fill} lies inside [{lo}, {hi}]")
        valid = (raw >= lo) & (raw <= hi)
        out[key] = np.where(valid, raw * scale, np.nan).astype(np.float32)
    return out


def build_year(paths: list[Path], year: int) -> dict[str, np.ndarray]:
    """Merge the six-month files onto the full-year hourly grid."""
    halves = [read_omni_half(p) for p in paths]
    time_unix_s = np.concatenate([h["time_unix_s"] for h in halves])
    order = np.argsort(time_unix_s)
    time_unix_s = time_unix_s[order]

    grid = year_hour_grid(year)
    if time_unix_s.shape != grid.shape or not np.array_equal(time_unix_s, grid):
        raise ValueError(f"{year}: OMNI time axis is not the complete hourly year "
                         f"({time_unix_s.size} samples, expected {grid.size})")

    arrays: dict[str, np.ndarray] = {"time_unix_s": grid}
    for key in VARIABLES:
        arrays[key] = np.concatenate([h[key] for h in halves])[order]
    return arrays


def verify_year(arrays: dict[str, np.ndarray], year: int) -> dict[str, float]:
    """Check the structure of one year of indices and return its summary statistics."""
    t = arrays["time_unix_s"]
    if not np.all(np.diff(t) == SECONDS_PER_HOUR):
        raise ValueError(f"{year}: hourly grid is not contiguous")

    kp = arrays["kp"]
    if np.isfinite(kp).any() and not (0.0 <= np.nanmin(kp) and np.nanmax(kp) <= 9.0):
        raise ValueError(f"{year}: kp outside [0, 9] after scaling "
                         f"({np.nanmin(kp)}, {np.nanmax(kp)})")

    # Kp is 3-hourly and repeated over each hour. The triples must align with blocks
    # starting at 00 UTC, otherwise the value of the containing hour is taken from the
    # wrong block.
    blocks = kp.reshape(-1, 3)
    equal_or_nan = np.isclose(blocks, blocks[:, :1], equal_nan=True)
    if not equal_or_nan.all():
        bad = int((~equal_or_nan.all(axis=1)).sum())
        raise ValueError(f"{year}: kp triples do not align with 3-hour blocks at 00 UTC "
                         f"({bad} of {blocks.shape[0]} blocks)")

    if year == 2003:
        day = np.datetime64(HALLOWEEN_DATE + "T00:00:00", "s").astype(np.int64)
        sel = (t >= day) & (t < day + 86400)
        got = {"kp_max": float(np.nanmax(arrays["kp"][sel])),
               "ae_max": float(np.nanmax(arrays["ae"][sel])),
               "dst_min": float(np.nanmin(arrays["dst"][sel]))}
        for key, expected in HALLOWEEN_REFERENCE.items():
            if not np.isclose(got[key], expected):
                raise ValueError(f"{year}: {HALLOWEEN_DATE} {key} is {got[key]}, "
                                 f"expected {expected}")
        print(f"       [check] {HALLOWEEN_DATE}: max Kp {got['kp_max']}, "
              f"max AE {got['ae_max']:.0f} nT, min Dst {got['dst_min']:.0f} nT "
              f"- matches reference", flush=True)

    return {"n_hours": int(t.size),
            "n_kp_missing": int((~np.isfinite(kp)).sum()),
            "kp_min": float(np.nanmin(kp)), "kp_max": float(np.nanmax(kp)),
            "kp_mean": float(np.nanmean(kp))}


class GeomagSeries:
    """Hourly OMNI2 indices with a lookup by time, used to attach Kp to the SSJ records.

    The years need not be contiguous. The lookup is a binary search on the stored time
    axis, and a time in a year which was never downloaded returns NaN.
    """

    def __init__(self, time_unix_s: np.ndarray, fields: dict[str, np.ndarray]) -> None:
        self.time_unix_s = np.asarray(time_unix_s, dtype=np.float64)
        self.fields = {k: np.asarray(v, dtype=np.float64) for k, v in fields.items()}

    @classmethod
    def load(cls, geomag_dir: str | Path, years: list[int] | None = None) -> "GeomagSeries":
        geomag_dir = Path(geomag_dir)
        paths = sorted(geomag_dir.glob("omni2_*.npz"))
        if years is not None:
            wanted = {f"omni2_{y}.npz" for y in years}
            paths = [p for p in paths if p.name in wanted]
            missing = wanted - {p.name for p in paths}
            if missing:
                raise FileNotFoundError(f"missing geomag years under {geomag_dir}: {sorted(missing)}")
        if not paths:
            raise FileNotFoundError(f"no omni2_*.npz under {geomag_dir}")

        chunks = [dict(np.load(p)) for p in paths]
        time_unix_s = np.concatenate([c["time_unix_s"] for c in chunks])
        order = np.argsort(time_unix_s)
        fields = {k: np.concatenate([c[k] for c in chunks])[order] for k in VARIABLES}
        return cls(time_unix_s[order], fields)

    def at(self, name: str, time_unix_s) -> np.ndarray:
        """Return the value of `name` for the hour containing each time, or NaN outside
        the coverage.

        For kp, this value is that of the containing 3-hour block since OMNI repeats the
        3-hourly value over its three hours (checked on write).
        """
        t = np.atleast_1d(np.asarray(time_unix_s, dtype=np.float64))
        values = self.fields[name]
        idx = np.searchsorted(self.time_unix_s, t, side="right") - 1
        clipped = np.clip(idx, 0, self.time_unix_s.size - 1)
        offset = t - self.time_unix_s[clipped]
        inside = (idx >= 0) & (offset >= 0.0) & (offset < SECONDS_PER_HOUR)
        return np.where(inside, values[clipped], np.nan)

    def kp_at(self, time_unix_s) -> np.ndarray:
        return self.at("kp", time_unix_s)


def years_from_manifest(manifest_path: Path) -> list[int]:
    if not manifest_path.exists():
        raise FileNotFoundError(f"{manifest_path} not found; pass --years explicitly")
    with manifest_path.open("r", newline="", encoding="utf-8") as f:
        return sorted({int(row["date"][:4]) for row in csv.DictReader(f)})


def write_readme(out_dir: Path) -> None:
    readme = {
        "description": "NASA/GSFC OMNI2 hourly geomagnetic and solar indices, for conditioning "
                       "DMSP SSJ spectra on geomagnetic activity.",
        "source": "NASA CDAWeb, omni/omni_cdaweb/hourly, omni2_h0_mrg1hr_<YYYY><0101|0701>_v01.cdf",
        "citation": "King & Papitashvili, OMNI combined dataset. Kp itself is republished from "
                    "GFZ Helmholtz Centre, DOI 10.5880/Kp.0001 - cite GFZ for Kp.",
        "layout": "omni2_<YYYY>.npz, one file per UTC year, on the native hourly OMNI grid",
        "scope": "These are planetary/global indices with no location dependence; a single "
                 "scalar per time applies everywhere on Earth.",
        "per_year_file_keys": {
            "time_unix_s": "(n,) float64, whole hours over the full UTC year (8760, or 8784 if leap)",
            "kp": "(n,) float32, Kp 0-9 in natural units (the file stores Kp*10 as an integer)",
            "ap": "(n,) float32, ap index, nT",
            "ae": "(n,) float32, AE index, nT, WDC Kyoto",
            "al": "(n,) float32, AL index, nT",
            "au": "(n,) float32, AU index, nT",
            "dst": "(n,) float32, Dst index, nT, WDC Kyoto",
            "f107": "(n,) float32, F10.7 daily solar radio flux, 1e-22 W m^-2 Hz^-1",
            "pc_n": "(n,) float32, PC(N) polar cap index",
        },
        "missing_data": "NaN. Each variable is masked using its own VALIDMIN/VALIDMAX from the "
                        "CDF, which excludes that variable's FILLVAL (KP 99, AE 9999, DST 99999).",
        "notes": [
            "Kp is natively 3-hourly and broadcast to hourly, so its values repeat in triples. "
            "The triples are verified on write to start at 00 UTC, so taking the value of the "
            "hour containing a timestamp yields exactly its 3-hour block.",
            "Hourly AE flattens substorm structure: on 2003-10-29 the hourly peak is 2241 nT "
            "while omni_hro_1min peaks at 4056 nT. Kp, being 3-hourly, loses nothing at hourly.",
            "For conditioning, Kp/9 is the natural scaling into the context vector.",
        ],
        "loading": "from download_kp import GeomagSeries; "
                   "GeomagSeries.load('dataset/geomag').kp_at(time_unix_s)",
    }
    (out_dir / "README.json").write_text(json.dumps(readme, indent=2), encoding="utf-8")


def write_manifest(out_dir: Path, rows: list[dict]) -> None:
    rows = sorted(rows, key=lambda r: r["year"])
    with (out_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--years", nargs="+", type=int, default=None,
                        help="UTC years to fetch; default: every year in the SSJ manifest")
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"),
                        help="SSJ dataset root, read for --years and written under")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="where the per-year npz files go (default: <dataset-dir>/geomag)")
    parser.add_argument("--cache-dir", type=Path, default=Path("omni_cdf"),
                        help="where the raw OMNI2 CDFs are kept, so a rebuild needs no re-download")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--overwrite", action="store_true", help="rebuild years already on disk")
    parser.add_argument("--dry-run", action="store_true", help="list what would be fetched")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = args.out_dir or args.dataset_dir / "geomag"

    if args.years is None:
        years = years_from_manifest(args.dataset_dir / "manifest.csv")
        print(f"[years] {years} (from {args.dataset_dir / 'manifest.csv'})", flush=True)
    else:
        years = sorted(set(args.years))

    if args.dry_run:
        for year in years:
            for stamp in HALF_YEAR_STAMPS:
                print(f"[dry-run] {OMNI_URL.format(year=year, stamp=stamp)}", flush=True)
            print(f"[dry-run] -> {out_dir / f'omni2_{year}.npz'}", flush=True)
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {"built": 0, "skipped": 0, "failed": 0}
    rows: list[dict] = []

    for year in years:
        out_path = out_dir / f"omni2_{year}.npz"
        lo, hi = COVERAGE
        if not lo <= year <= hi:
            print(f"[skip] {year}: outside OMNI2 hourly coverage {lo}-{hi}", flush=True)
            counts["failed"] += 1
            continue
        if out_path.exists() and not args.overwrite:
            rows.append({"year": year, **verify_year(dict(np.load(out_path)), year),
                         "path": out_path.name})
            counts["skipped"] += 1
            print(f"[skip] {year}: {out_path.name} already built", flush=True)
            continue

        try:
            paths = []
            for stamp in HALF_YEAR_STAMPS:
                url = OMNI_URL.format(year=year, stamp=stamp)
                path = args.cache_dir / str(year) / url.rsplit("/", 1)[-1]
                status = download(url, path, args.timeout, args.retries, overwrite=False)
                print(f"[{status}] {path.name} ({path.stat().st_size / 1e6:.1f} MB)", flush=True)
                paths.append(path)

            arrays = build_year(paths, year)
            stats = verify_year(arrays, year)
        except Exception as exc:  # noqa: BLE001 (a failed year does not stop the run)
            print(f"[error] {year}: {exc}", flush=True)
            counts["failed"] += 1
            continue

        np.savez_compressed(out_path, **arrays)
        rows.append({"year": year, **stats, "path": out_path.name})
        counts["built"] += 1
        print(f"[ok] {out_path.name} ({out_path.stat().st_size / 1e3:.0f} kB, "
              f"{stats['n_hours']} hours, Kp {stats['kp_min']:.1f}-{stats['kp_max']:.1f}, "
              f"mean {stats['kp_mean']:.2f}, {stats['n_kp_missing']} missing)", flush=True)

    if rows:
        write_readme(out_dir)
        write_manifest(out_dir, rows)
        print(f"[manifest] {out_dir / 'manifest.csv'} ({len(rows)} years)", flush=True)
    print(f"[summary] {counts}", flush=True)
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
