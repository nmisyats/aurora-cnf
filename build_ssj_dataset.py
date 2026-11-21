#!/usr/bin/env python3
"""
Convert the DMSP SSJ CDF files of Redmon et al. (2017) into a compact dataset with one
NumPy file per satellite-day.

The raw counts and the background estimate are stored separately. The flux is then a
function of them and the integer counts are kept for a Poisson observation model.

The geometric factors are stored per day to track the degradation of the
detector over time (e.g. for F16, the sensitivity of the 30 eV channel roughly halves
between 2003 and 2014, while the 30 keV channel is unchanged).

The fluxes below match the differential energy flux of the CDF files to a median relative
error of 3e-8:

    differential number flux  = (counts - background) / G          [cm^-2 s^-1 sr^-1 eV^-1]
    differential energy flux  = E * (counts - background) / G      [cm^-2 s^-1 sr^-1]

where G is ELE_GEOMETRIC or ION_GEOMETRIC (cm^2 eV ster sec) already include
the accumulation time.

Since the CDF files store the channels in descending energy, the channels are reordered
to ascending energy on write.

Example:
  python build_ssj_dataset.py --data-dir dmsp_ssj_cdf --out-dir dataset
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ssj_channels import DELTA_E_EV, ENERGY_EV, SSJ5_CHANNELS

FILENAME_FIELDS = 4  # dmsp-f16_ssj_precipitating-electrons-ions_20031029_v1.1.2.cdf


def ascending_channels() -> list[int]:
    return sorted(SSJ5_CHANNELS, key=lambda ch: ENERGY_EV[ch])


def read_cdf_day(path: Path, species: list[str]) -> dict[str, np.ndarray]:
    import cdflib

    cdf = cdflib.CDF(str(path))
    energies = np.asarray(cdf.varget("CHANNEL_ENERGIES"), dtype=np.float64)
    order = np.argsort(energies)  # the CDF files store the channels in descending energy

    expected = np.array([ENERGY_EV[ch] for ch in ascending_channels()])
    if not np.allclose(energies[order], expected):
        raise ValueError(f"{path.name}: unexpected energy grid {energies[order]}")

    epoch = cdf.varget("Epoch")
    time_unix_s = cdflib.cdfepoch.to_datetime(epoch).astype("datetime64[ns]").astype(np.int64) / 1e9

    arrays: dict[str, np.ndarray] = {
        "time_unix_s": time_unix_s.astype(np.float64),
        "cgm_lat": np.asarray(cdf.varget("SC_AACGM_LAT"), dtype=np.float32),
        "mlt": np.asarray(cdf.varget("SC_AACGM_LTIME"), dtype=np.float32),
        "geo_lat": np.asarray(cdf.varget("SC_GEOCENTRIC_LAT"), dtype=np.float32),
        "geo_lon": np.asarray(cdf.varget("SC_GEOCENTRIC_LON"), dtype=np.float32),
    }

    valid = np.ones(len(time_unix_s), dtype=bool)
    for sp in species:
        prefix = "ELE" if sp == "electron" else "ION"
        counts = np.asarray(cdf.varget(f"{prefix}_COUNTS_OBS"), dtype=np.float64)[:, order]
        bkg = np.asarray(cdf.varget(f"{prefix}_COUNTS_BKG"), dtype=np.float64)[:, order]
        std = np.asarray(cdf.varget(f"{prefix}_DIFF_ENERGY_FLUX_STD"), dtype=np.float32)[:, order]
        geom = np.asarray(cdf.varget(f"{prefix}_GEOMETRIC"), dtype=np.float64)[order]

        # Counts reach about 1.6e5, which would overflow int16.
        arrays[f"{sp}_counts"] = np.nan_to_num(counts, nan=-1.0).astype(np.int32)
        arrays[f"{sp}_background"] = np.nan_to_num(bkg, nan=-1.0).astype(np.float32)
        arrays[f"{sp}_flux_std"] = std
        arrays[f"{sp}_geometric"] = geom
        valid &= np.isfinite(counts).any(axis=1)

    # A record is missing where the CDF fills the whole row with NaN.
    arrays["missing_mask"] = ~valid
    return arrays


def day_output_path(out_dir: Path, satellite: str, date: str) -> Path:
    return out_dir / satellite.upper() / date[:4] / f"{satellite.upper()}_{date}.npz"


def write_energy_bins(out_dir: Path) -> None:
    channels = ascending_channels()
    np.savez(
        out_dir / "energy_bins.npz",
        energy_bin_centers_ev=np.array([ENERGY_EV[ch] for ch in channels], dtype=np.float64),
        energy_bin_widths_ev=np.array([DELTA_E_EV[ch] for ch in channels], dtype=np.float64),
        energy_channel_numbers=np.array(channels, dtype=np.int16),
    )


def write_readme(out_dir: Path, species: list[str]) -> None:
    readme = {
        "description": "DMSP SSJ precipitating particle data from the Redmon et al. (2017) CDF release.",
        "source": "NASA CDAWeb, dmsp/dmspNN/ssj/precipitating-electrons-ions",
        "layout": "<satellite>/<year>/<satellite>_<YYYYMMDD>.npz, one file per satellite-day",
        "species": species,
        "flux_from_stored_values": {
            "differential_number_flux": "(counts - background) / geometric   [cm^-2 s^-1 sr^-1 eV^-1]",
            "differential_energy_flux": "E * (counts - background) / geometric   [cm^-2 s^-1 sr^-1]",
            "note": "geometric is stored PER DAY because it tracks detector degradation over the mission",
        },
        "per_day_file_keys": {
            "time_unix_s": "(n,) float64, 1 s cadence over the full UTC day",
            "cgm_lat": "(n,) float32, AACGM latitude in degrees, 1 s cadence",
            "mlt": "(n,) float32, AACGM magnetic local time in hours 0-24, cyclic, 1 s cadence",
            "geo_lat": "(n,) float32, geocentric latitude, degrees",
            "geo_lon": "(n,) float32, geocentric longitude, degrees",
            "<species>_counts": "(n, 19) int32, raw observed counts, ascending energy; -1 marks no measurement",
            "<species>_background": "(n, 19) float32, penetrating-radiation background estimate; -1 marks no measurement",
            "<species>_flux_std": "(n, 19) float32, fractional uncertainty on the differential flux",
            "<species>_geometric": "(19,) float64, geometric factors for THIS DAY, units cm^2 eV ster sec",
            "missing_mask": "(n,) bool, True where the whole record is absent",
        },
        "shared_files": {
            "energy_bins.npz": "energy_bin_centers_ev, energy_bin_widths_ev, energy_channel_numbers (ascending energy)",
            "manifest.csv": "satellite, date, n_records, n_missing, time_start, time_end, path",
        },
        "notes": [
            "counts - background can be <= 0; that means no significant signal above background, not bad data.",
            "Redmon et al. document the lowest-energy channels as unreliable (ground calibration and spacecraft charging).",
            "Nothing here is floored, log-scaled or filtered; that is left to the loader.",
        ],
    }
    (out_dir / "README.json").write_text(json.dumps(readme, indent=2), encoding="utf-8")


def load_processed(manifest_path: Path) -> set[tuple[str, str]]:
    """Return the satellite-days already built, with the keys used by the resume check.

    The manifest stores the satellite in upper case, while parse_name returns it in
    lower case, and so both are converted to upper case. Without this conversion, the
    lookup would never match, every run would process every file again, and
    append_manifest would add a duplicate row per file, which the dataloader would then
    count twice.
    """
    if not manifest_path.exists():
        return set()
    with manifest_path.open("r", newline="", encoding="utf-8") as f:
        return {(row["satellite"].upper(), row["date"]) for row in csv.DictReader(f)}


def append_manifest(manifest_path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    is_new = not manifest_path.exists()
    with manifest_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if is_new:
            writer.writeheader()
        writer.writerows(rows)


def parse_name(path: Path) -> tuple[str, str] | None:
    parts = path.stem.split("_")
    if len(parts) < FILENAME_FIELDS:
        return None
    satellite = parts[0].split("-")[-1]  # dmsp-f16 -> f16
    date = parts[-2]
    return (satellite, date) if date.isdigit() and len(date) == 8 else None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("dmsp_ssj_cdf"))
    parser.add_argument("--out-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--species", nargs="+", default=["electron"], choices=["electron", "ion"])
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_energy_bins(args.out_dir)
    write_readme(args.out_dir, args.species)

    manifest_path = args.out_dir / "manifest.csv"
    done = set() if args.overwrite else load_processed(manifest_path)
    rows: list[dict] = []
    counts = {"processed": 0, "skipped": 0, "failed": 0}

    files = sorted(args.data_dir.glob("*/*/*.cdf"))
    print(f"[input] {len(files)} CDF files under {args.data_dir}", flush=True)

    for path in files:
        parsed = parse_name(path)
        if parsed is None:
            print(f"[error] cannot parse {path.name}", flush=True)
            counts["failed"] += 1
            continue
        satellite, date = parsed
        if (satellite.upper(), date) in done:
            counts["skipped"] += 1
            continue
        try:
            arrays = read_cdf_day(path, args.species)
        except Exception as exc:  # noqa: BLE001 (a failed file is reported and skipped)
            print(f"[error] {path.name}: {exc}", flush=True)
            counts["failed"] += 1
            continue

        out_path = day_output_path(args.out_dir, satellite, date)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_path, **arrays)
        rows.append({
            "satellite": satellite.upper(),
            "date": date,
            "n_records": int(arrays["time_unix_s"].shape[0]),
            "n_missing": int(arrays["missing_mask"].sum()),
            "time_start": float(arrays["time_unix_s"][0]),
            "time_end": float(arrays["time_unix_s"][-1]),
            "path": str(out_path.relative_to(args.out_dir)),
        })
        counts["processed"] += 1
        print(f"[ok] {path.name} -> {out_path.name} "
              f"({rows[-1]['n_records'] - rows[-1]['n_missing']} valid records)", flush=True)

    append_manifest(manifest_path, rows)
    print(f"[summary] {counts}", flush=True)
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
