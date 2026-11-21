"""
Tests of ssj_dataset.py on the whole dataset. The loaders are built as in a training run,
and the first training batch is checked.
"""

from ssj_dataset import FluxNormalizer, load_manifest, make_dataloader, split_manifest


def test_dataloaders(dataset_dir):
    manifest = load_manifest(dataset_dir)
    train_manifest, val_manifest = split_manifest(manifest, val_fraction=0.1)
    assert len(train_manifest) > 0 and len(val_manifest) > 0

    train_dataset, train_loader = make_dataloader(dataset_dir, train_manifest, batch_size=64)
    assert len(train_dataset) > 0
    assert train_dataset.context_names == ["cgm_lat/90", "sin_mlt", "cos_mlt", "kp/9"]

    normalizer = FluxNormalizer().fit(train_dataset)
    assert (normalizer.std > 0).all()
    train_dataset.normalizer = normalizer
    _, val_loader = make_dataloader(dataset_dir, val_manifest, batch_size=64, normalizer=normalizer,
                                    shuffle=False)
    assert len(val_loader) > 0

    batch = next(iter(train_loader))
    assert tuple(batch["log_flux"].shape) == (64, 19)
    assert tuple(batch["context"].shape) == (64, 4)
    assert batch["context"].abs().max() <= 1.0
    assert (batch["context"][:, 3] >= 0).all()
    assert ((batch["kp"] >= 0) & (batch["kp"] <= 9)).all()
    assert set(batch["satellite"]) <= {"F16", "F17", "F18"}
