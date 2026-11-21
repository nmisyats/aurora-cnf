#!/usr/bin/env python3
"""
Load a set of days of the SSJ dataset into memory as tensors, usually on the GPU.

The tensors hold only the oval records, with one log-flux vector and one context vector
per record. The whole training set takes about 0.5 GB.
"""

from __future__ import annotations

import numpy as np
import torch

from ssj_dataset import FluxNormalizer, SSJFluxDataset


class SpectrumTensors:
    """All the records of a set of days. log_flux and context are on the device, and the
    other arrays stay on the CPU.
    """

    def __init__(self, log_flux, context, cgm_lat, mlt, kp, time_unix_s, context_names):
        self.log_flux = log_flux
        self.context = context
        self.cgm_lat = cgm_lat
        self.mlt = mlt
        self.kp = kp
        self.time_unix_s = time_unix_s
        self.context_names = context_names

    def __len__(self):
        return self.log_flux.shape[0]

    @property
    def n_channels(self):
        return self.log_flux.shape[1]

    @property
    def context_dim(self):
        return self.context.shape[1]

    def normalize_(self, normalizer):
        """Standardize each channel in place with the statistics of `normalizer`."""
        device = self.log_flux.device
        mean = torch.as_tensor(normalizer.mean, device=device)
        std = torch.as_tensor(normalizer.std, device=device)
        self.log_flux = (self.log_flux - mean) / std
        return self

    def batches(self, batch_size, shuffle=True):
        """Yield (log_flux, context) batches, shuffled when `shuffle` is set."""
        device = self.log_flux.device
        order = (torch.randperm(len(self), device=device) if shuffle
                 else torch.arange(len(self), device=device))
        for start in range(0, len(self), batch_size):
            idx = order[start:start + batch_size]
            yield self.log_flux[idx], self.context[idx]

    def n_batches(self, batch_size):
        return (len(self) + batch_size - 1) // batch_size


def build(dataset_dir, manifest, normalizer=None, use_kp=True, device="cpu"):
    """Load the records of the days in `manifest` into tensors on `device`. Nothing is cached."""
    dataset = SSJFluxDataset(dataset_dir, manifest, normalizer=normalizer, use_kp=use_kp)
    blocks = list(dataset.iter_blocks())
    stack = lambda i: np.concatenate([b[i] for b in blocks])
    return SpectrumTensors(
        log_flux=torch.from_numpy(stack(0)).to(device),
        context=torch.from_numpy(stack(1)).to(device),
        cgm_lat=stack(2), mlt=stack(3), kp=stack(4), time_unix_s=stack(5),
        context_names=dataset.context_names,
    )


def fit_normalizer(tensors):
    """Return a FluxNormalizer with the per-channel mean and standard deviation of all
    the records."""
    values = tensors.log_flux.cpu().numpy()
    normalizer = FluxNormalizer()
    normalizer.mean = values.mean(axis=0)
    normalizer.std = values.std(axis=0)
    normalizer.std[normalizer.std == 0] = 1.0
    return normalizer
