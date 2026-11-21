#!/usr/bin/env python3
"""
PyTorch Dataset, Sampler and DataLoader for the DMSP SSJ dataset built by
build_ssj_dataset.py (dataset/<sat>/<year>/<sat>_<YYYYMMDD>.npz, with
dataset/energy_bins.npz and dataset/manifest.csv).

SSJFluxDataset converts the stored counts on the fly to the flux
(counts - background) / geometric, with the geometric factors of each day, sets the
channels without signal to the flux of one count, and takes log10.

A record is dropped if missing_mask is set, or if its |cgm_lat| falls outside
cgm_lat_range (by default the auroral oval, in either hemisphere).

The context vector is [cgm_lat/90, sin MLT, cos MLT, Kp/9], with Kp looked up in
dataset/geomag (see download_kp.py) by the timestamp of each record. With use_kp=False,
the context is 3-dimensional.

__init__ opens every file once and reads only cgm_lat and missing_mask to find the rows
which pass the filters. __getitem__ then loads the arrays of a day lazily through a small
least-recently-used (LRU) cache. FileBlockShuffleSampler shuffles the files and the rows
within each file at every epoch.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from download_kp import GeomagSeries

DEFAULT_CGM_LAT_RANGE = (60.0, 80.0)
KP_SCALE = 9.0  # Kp/9 lies in [0, 1]


def load_manifest(dataset_dir: str | Path) -> pd.DataFrame:
    return pd.read_csv(Path(dataset_dir) / "manifest.csv")


def split_manifest(
    manifest: pd.DataFrame, val_fraction: float = 0.1, seed: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the manifest by satellite-day, stratified per satellite."""
    rng = np.random.default_rng(seed)
    train_parts, val_parts = [], []
    for _, group in manifest.groupby("satellite"):
        order = rng.permutation(len(group))
        n_val = max(1, int(round(len(group) * val_fraction)))
        val_parts.append(group.iloc[order[:n_val]])
        train_parts.append(group.iloc[order[n_val:]])
    train = pd.concat(train_parts).reset_index(drop=True)
    val = pd.concat(val_parts).reset_index(drop=True)
    return train, val


class FluxNormalizer:
    """Per-channel standardization (z-score) of the log10 floored differential number flux.

    The normalizer is fitted on the training split and reused for the validation and test sets.
    """

    def __init__(self) -> None:
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    def fit(
        self, dataset: "SSJFluxDataset", max_samples: int = 200_000, max_files: int = 200, seed: int = 0
    ) -> "FluxNormalizer":
        """Fit the mean and standard deviation on a random subset of files, with a bounded
        number of rows per file.
        """
        rng = np.random.default_rng(seed)
        n_files = len(dataset.manifest)
        file_order = rng.permutation(n_files)
        per_file_budget = max(1, max_samples // min(max_files, n_files))

        samples: list[np.ndarray] = []
        for file_idx in file_order[:max_files]:
            start, stop = int(dataset._offsets[file_idx]), int(dataset._offsets[file_idx + 1])
            if stop == start:
                continue
            rows = rng.choice(np.arange(start, stop), size=min(per_file_budget, stop - start), replace=False)
            samples.extend(dataset.get_raw_log_flux(int(idx)) for idx in rows)
            if len(samples) >= max_samples:
                break

        stacked = np.stack(samples)
        self.mean = stacked.mean(axis=0)
        self.std = stacked.std(axis=0)
        self.std[self.std == 0] = 1.0
        return self

    def transform(self, log_flux: np.ndarray) -> np.ndarray:
        return (log_flux - self.mean) / self.std

    def inverse_transform(self, normalized: np.ndarray) -> np.ndarray:
        return normalized * self.std + self.mean

    def save(self, path: str | Path) -> None:
        np.savez(path, mean=self.mean, std=self.std)

    @classmethod
    def load(cls, path: str | Path) -> "FluxNormalizer":
        data = np.load(path)
        obj = cls()
        obj.mean, obj.std = data["mean"], data["std"]
        return obj


class SSJFluxDataset(Dataset):
    def __init__(
        self,
        dataset_dir: str | Path,
        manifest: pd.DataFrame,
        species: str = "electron",
        cgm_lat_range: tuple[float, float] = DEFAULT_CGM_LAT_RANGE,
        normalizer: FluxNormalizer | None = None,
        cache_size: int = 8,
        use_kp: bool = True,
        geomag_dir: str | Path | None = None,
    ) -> None:
        if species not in ("electron", "ion"):
            raise ValueError("species must be 'electron' or 'ion'")
        self.dataset_dir = Path(dataset_dir)
        self.species = species
        self.cgm_lat_range = cgm_lat_range
        self.normalizer = normalizer
        self.manifest = manifest.reset_index(drop=True)
        self.use_kp = use_kp
        self.context_names = ["cgm_lat/90", "sin_mlt", "cos_mlt"] + (["kp/9"] if use_kp else [])
        self.context_dim = len(self.context_names)

        energy = np.load(self.dataset_dir / "energy_bins.npz")
        self.bin_centers_ev = energy["energy_bin_centers_ev"]
        self.bin_widths_ev = energy["energy_bin_widths_ev"]
        self.n_channels = len(self.bin_centers_ev)

        self._counts_key = f"{species}_counts"
        self._background_key = f"{species}_background"
        self._geometric_key = f"{species}_geometric"

        # Kp is looked up once per file and stored parallel to _valid_row_indices.
        series = self._load_geomag(geomag_dir) if use_kp else None

        self._valid_row_indices: list[np.ndarray] = []
        self._kp: list[np.ndarray | None] = []
        offsets = [0]
        n_dropped_no_kp = 0
        lo, hi = cgm_lat_range
        for i, (_, row) in enumerate(self.manifest.iterrows(), start=1):
            with np.load(self.dataset_dir / row["path"]) as data:
                cgm_lat = data["cgm_lat"]
                missing = data["missing_mask"]
                time_unix_s = data["time_unix_s"] if use_kp else None
            keep = (~missing) & (np.abs(cgm_lat) > lo) & (np.abs(cgm_lat) < hi)

            kp = None
            if use_kp:
                kp = series.kp_at(time_unix_s)
                # Records without Kp are dropped.
                n_dropped_no_kp += int((keep & ~np.isfinite(kp)).sum())
                keep &= np.isfinite(kp)

            valid_idx = np.flatnonzero(keep).astype(np.int32)
            self._valid_row_indices.append(valid_idx)
            self._kp.append(kp[valid_idx].astype(np.float32) if use_kp else None)
            offsets.append(offsets[-1] + len(valid_idx))
            if i % 200 == 0:
                print(f"[SSJFluxDataset] indexed {i}/{len(self.manifest)} files", flush=True)
        self._offsets = np.array(offsets, dtype=np.int64)
        if n_dropped_no_kp:
            print(f"[SSJFluxDataset] dropped {n_dropped_no_kp} records with no Kp coverage",
                  flush=True)

        self._cache: OrderedDict[int, dict] = OrderedDict()
        self._cache_size = cache_size

    def _load_geomag(self, geomag_dir: str | Path | None) -> GeomagSeries:
        geomag_dir = Path(geomag_dir) if geomag_dir is not None else self.dataset_dir / "geomag"
        years = sorted({int(str(d)[:4]) for d in self.manifest["date"]})
        try:
            return GeomagSeries.load(geomag_dir, years=years)
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"{exc}. Fetch them with:\n"
                f"    python download_kp.py --years {' '.join(str(y) for y in years)}\n"
                f"or construct the dataset with use_kp=False for the 3-dimensional context."
            ) from None

    def __len__(self) -> int:
        return int(self._offsets[-1])

    def file_index_for(self, global_idx: int) -> int:
        return int(np.searchsorted(self._offsets, global_idx, side="right") - 1)

    def _load_file(self, file_idx: int) -> dict:
        cached = self._cache.get(file_idx)
        if cached is not None:
            self._cache.move_to_end(file_idx)
            return cached
        row = self.manifest.iloc[file_idx]
        with np.load(self.dataset_dir / row["path"]) as data:
            arrays = {key: data[key] for key in data.files}
        arrays["satellite"] = row["satellite"]
        self._cache[file_idx] = arrays
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return arrays

    def _resolve(self, global_idx: int) -> tuple[dict, int, int, int]:
        """Return the day arrays, the row in the day, the file index, and the position within
        the valid rows of that file. The last two index the Kp array of the file.
        """
        if not 0 <= global_idx < len(self):
            raise IndexError(global_idx)
        file_idx = self.file_index_for(global_idx)
        local_pos = int(global_idx - self._offsets[file_idx])
        row_idx = int(self._valid_row_indices[file_idx][local_pos])
        return self._load_file(file_idx), row_idx, file_idx, local_pos

    def get_raw_flux(self, global_idx: int) -> np.ndarray:
        """Return the floored differential number flux j(E), in cm^-2 s^-1 sr^-1 eV^-1.

        The flux is (counts - background) / geometric. Channels where this value is <= 0 are set
        to the flux of one count, 1 / geometric.
        """
        arrays, row_idx, _, _ = self._resolve(global_idx)
        geometric = arrays[self._geometric_key]
        counts = arrays[self._counts_key][row_idx].astype(np.float64)
        background = arrays[self._background_key][row_idx].astype(np.float64)
        signal = counts - background
        flux = signal / geometric
        floor = 1.0 / geometric
        return np.where(signal > 0, flux, floor).astype(np.float32)

    def get_raw_log_flux(self, global_idx: int) -> np.ndarray:
        """Return log10(get_raw_flux(global_idx)) before normalization."""
        return np.log10(self.get_raw_flux(global_idx))

    def iter_files(self):
        """Yield (global_offset, flux, signal_counts) for each file, over the valid rows only.

        The flux is floored, and `signal_counts` is counts - background.
        """
        for file_idx in range(len(self.manifest)):
            rows = self._valid_row_indices[file_idx]
            if len(rows) == 0:
                continue
            arrays = self._load_file(file_idx)
            geometric = arrays[self._geometric_key]
            counts = arrays[self._counts_key][rows].astype(np.float64)
            background = arrays[self._background_key][rows].astype(np.float64)
            signal = counts - background
            flux = np.where(signal > 0, signal / geometric, 1.0 / geometric)
            yield int(self._offsets[file_idx]), flux, signal

    def iter_blocks(self):
        """Yield (log_flux, context, cgm_lat, mlt, kp, time_unix_s) for each file, over the
        valid rows only.

        This method is the vectorized equivalent of __getitem__ over a whole file, used by
        ssj_tensors.py. It follows the dtypes of __getitem__ step by step, and the two agree bit
        for bit (test/test_ssj_tensors.py).
        """
        for file_idx in range(len(self.manifest)):
            rows = self._valid_row_indices[file_idx]
            if len(rows) == 0:
                continue
            arrays = self._load_file(file_idx)
            geometric = arrays[self._geometric_key]
            counts = arrays[self._counts_key][rows].astype(np.float64)
            background = arrays[self._background_key][rows].astype(np.float64)
            signal = counts - background
            flux = np.where(signal > 0, signal / geometric, 1.0 / geometric).astype(np.float32)
            log_flux = np.log10(flux)
            if self.normalizer is not None:
                log_flux = self.normalizer.transform(log_flux)

            cgm_lat = arrays["cgm_lat"][rows].astype(np.float64)
            mlt = arrays["mlt"][rows].astype(np.float64)
            mlt_radians = 2.0 * np.pi * mlt / 24.0
            columns = [cgm_lat / 90.0, np.sin(mlt_radians), np.cos(mlt_radians)]

            kp = (self._kp[file_idx].astype(np.float64) if self.use_kp
                  else np.full(len(rows), np.nan))
            if self.use_kp:
                columns.append(kp / KP_SCALE)

            yield (log_flux.astype(np.float32),
                   np.stack(columns, axis=1).astype(np.float32),
                   cgm_lat.astype(np.float32),
                   mlt.astype(np.float32),
                   kp.astype(np.float32),
                   arrays["time_unix_s"][rows])

    def __getitem__(self, global_idx: int) -> dict:
        arrays, row_idx, file_idx, local_pos = self._resolve(global_idx)
        log_flux = self.get_raw_log_flux(global_idx)
        if self.normalizer is not None:
            log_flux = self.normalizer.transform(log_flux)

        cgm_lat = float(arrays["cgm_lat"][row_idx])
        mlt = float(arrays["mlt"][row_idx])
        mlt_radians = 2.0 * np.pi * mlt / 24.0
        context = [cgm_lat / 90.0, np.sin(mlt_radians), np.cos(mlt_radians)]

        # kp is NaN only when use_kp is False.
        kp = float(self._kp[file_idx][local_pos]) if self.use_kp else float("nan")
        if self.use_kp:
            context.append(kp / KP_SCALE)

        return {
            "log_flux": torch.from_numpy(log_flux),
            "context": torch.tensor(context, dtype=torch.float32),
            "cgm_lat": cgm_lat,
            "mlt": mlt,
            "kp": kp,
            "satellite": str(arrays["satellite"]),
            "time_unix_s": float(arrays["time_unix_s"][row_idx]),
        }


class FileBlockShuffleSampler(Sampler[int]):
    """Sampler which shuffles the satellite-day files at every epoch, and then the rows
    within each file. A DataLoader therefore reads mostly from one file at a time.
    """

    def __init__(self, dataset: SSJFluxDataset, seed: int = 0) -> None:
        self.dataset = dataset
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        file_order = rng.permutation(len(self.dataset.manifest))
        for file_idx in file_order:
            start, stop = int(self.dataset._offsets[file_idx]), int(self.dataset._offsets[file_idx + 1])
            if stop == start:
                continue
            yield from rng.permutation(np.arange(start, stop)).tolist()

    def __len__(self) -> int:
        return len(self.dataset)


def make_dataloader(
    dataset_dir: str | Path,
    manifest: pd.DataFrame,
    batch_size: int,
    species: str = "electron",
    cgm_lat_range: tuple[float, float] = DEFAULT_CGM_LAT_RANGE,
    normalizer: FluxNormalizer | None = None,
    shuffle: bool = True,
    drop_last: bool = False,
    num_workers: int = 0,
    seed: int = 0,
    use_kp: bool = True,
    geomag_dir: str | Path | None = None,
) -> tuple[SSJFluxDataset, DataLoader]:
    dataset = SSJFluxDataset(
        dataset_dir, manifest, species=species, cgm_lat_range=cgm_lat_range,
        normalizer=normalizer, use_kp=use_kp, geomag_dir=geomag_dir
    )
    sampler = FileBlockShuffleSampler(dataset, seed=seed) if shuffle else None
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        drop_last=drop_last,
    )
    return dataset, loader
