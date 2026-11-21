"""
Tests of ssj_tensors.py on the first three days of the dataset. The tensors must equal
the records returned by SSJFluxDataset exactly.
"""

import numpy as np

import ssj_tensors
from ssj_dataset import SSJFluxDataset, load_manifest


def test_tensors_equal_dataset_records(dataset_dir):
    manifest = load_manifest(dataset_dir).head(3)
    dataset = SSJFluxDataset(dataset_dir, manifest)
    tensors = ssj_tensors.build(dataset_dir, manifest)
    assert len(tensors) == len(dataset)

    normalizer = ssj_tensors.fit_normalizer(tensors)
    dataset.normalizer = normalizer
    normalized = ssj_tensors.build(dataset_dir, manifest, normalizer=normalizer)

    rng = np.random.default_rng(0)
    probe = rng.choice(len(dataset), size=min(2000, len(dataset)), replace=False)
    bad = 0
    for i in probe:
        item = dataset[int(i)]
        bad += not np.array_equal(item["log_flux"].numpy(), normalized.log_flux[i].numpy())
        bad += not np.array_equal(item["context"].numpy(), normalized.context[i].numpy())
    assert bad == 0

    covered = sum(len(x) for x, _ in tensors.batches(4096))
    assert covered == len(tensors)
