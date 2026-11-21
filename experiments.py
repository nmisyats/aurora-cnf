"""
Shared code of train.ipynb, evaluate.ipynb and ablations.ipynb.

The days are split by whole satellite-day, stratified per satellite, into the following
sets:
  test   10% of the days, used only for evaluation;
  train  the other 90% of the days, on which every reported model is trained;
  tune   10% of the training days, used only to select the learning rate;
  fit    the training days minus the tuning days.

Scores are negative log-likelihoods (NLL) in nats per 19-channel spectrum, computed with
the natural logarithm of the density of the per-channel standardized log10 j. A lower
score is better. Only the differences between models are meaningful, and a difference of
d nats corresponds to a likelihood ratio of exp(d).

SSJFluxDataset sets a channel without signal above the background
(counts - background <= 0) to the flux of the counting floor 1/G.

Every trained model is cached in CHECKPOINT_DIR, keyed by its training days, context,
seed, learning rate, number of epochs, jitter and fixed training settings. Only a finished
run is reloaded.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import ssj_tensors
from cnf_model import ConditionalRealNVP
from ssj_dataset import FluxNormalizer, SSJFluxDataset, load_manifest, split_manifest

DATASET_DIR = Path("dataset")
CHECKPOINT_DIR = Path("checkpoints")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TEST_FRACTION = 0.1
TUNE_FRACTION = 0.1
ARCHITECTURE = dict(n_layers=8, hidden_dim=128, n_hidden=2)
BATCH_SIZE = 4096
WARMUP_STEPS = 300
GRAD_CLIP = 5.0
N_EPOCHS = 20
JITTER = 0.05
SEEDS = (0, 1, 2)

# Columns of the context [cgm_lat/90, sin MLT, cos MLT, Kp/9] given to the flow.
CONTEXTS = {"lat_mlt_kp": [0, 1, 2, 3], "lat_mlt": [0, 1, 2], "none": []}
MAIN_CONTEXT = "lat_mlt_kp"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def split_days() -> dict:
    """Return the manifests of the test, train, tune and fit days."""
    manifest = load_manifest(DATASET_DIR)
    train, test = split_manifest(manifest, TEST_FRACTION, seed=0)
    fit, tune = split_manifest(train, TUNE_FRACTION, seed=1)
    return {"train": train, "test": test, "fit": fit, "tune": tune}


class Split:
    """Records of a set of days, with the tensors on DEVICE and counts - background per
    channel, which defines the floor masks.
    """

    def __init__(self, days, normalizer: FluxNormalizer | None = None) -> None:
        self.days = days.reset_index(drop=True)
        self.tensors = ssj_tensors.build(DATASET_DIR, self.days, normalizer=normalizer, device=DEVICE)
        self.signal = np.concatenate(
            [s for _, _, s in SSJFluxDataset(DATASET_DIR, self.days).iter_files()])
        self.floor = self.signal <= 0
        self.floor_free = ~self.floor.any(axis=1)

    def __len__(self) -> int:
        return len(self.tensors)

    def context(self, context: str = MAIN_CONTEXT) -> torch.Tensor:
        return self.tensors.context[:, CONTEXTS[context]]


def load_data() -> SimpleNamespace:
    """Load the train and test records, standardized with the statistics of the training split."""
    days = split_days()
    train = Split(days["train"])
    normalizer = ssj_tensors.fit_normalizer(train.tensors)
    train.tensors.normalize_(normalizer)
    test = Split(days["test"], normalizer)
    energy = np.load(DATASET_DIR / "energy_bins.npz")
    return SimpleNamespace(days=days, normalizer=normalizer, train=train, test=test,
                           energy_ev=energy["energy_bin_centers_ev"].astype(np.float64),
                           width_ev=energy["energy_bin_widths_ev"].astype(np.float64))


def to_log10_flux(normalizer: FluxNormalizer, standardized) -> np.ndarray:
    """Convert standardized values back to log10 j."""
    if torch.is_tensor(standardized):
        standardized = standardized.detach().cpu().numpy()
    return normalizer.inverse_transform(standardized.astype(np.float64))


def day_keys(days) -> list[str]:
    return sorted(f"{s}_{d}" for s, d in zip(days["satellite"], days["date"].astype(str)))


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def checkpoint_path(name, context, seed, lr, n_epochs, jitter) -> Path:
    return CHECKPOINT_DIR / f"{name}_{context}_dq{jitter:g}_lr{lr:g}_e{n_epochs}_s{seed}.pt"


def _flow_from_checkpoint(ck) -> ConditionalRealNVP:
    flow = ConditionalRealNVP(**ck["config"]).to(DEVICE)
    flow.load_state_dict(ck["state_dict"])
    flow.eval()
    return flow


def train_flow(split: Split, normalizer: FluxNormalizer, *, name: str, seed: int, lr: float,
               context: str = MAIN_CONTEXT, n_epochs: int = N_EPOCHS, jitter: float = JITTER,
               monitor: Split | None = None, allow_training: bool = True, verbose: bool = False):
    """Train one flow on `split`, or reload it if the same run finished before.

    `name` labels the training days in the file name. When given, `monitor` is scored after
    every epoch. Returns (flow, history), with one row per epoch. Training stops if the loss
    of an epoch is not finite, and the run is recorded as diverged.
    """
    key = dict(days=day_keys(split.days), context=context, seed=seed, lr=lr, n_epochs=n_epochs,
               jitter=jitter, batch_size=BATCH_SIZE, warmup=WARMUP_STEPS, grad_clip=GRAD_CLIP,
               architecture=ARCHITECTURE)
    path = checkpoint_path(name, context, seed, lr, n_epochs, jitter)
    if path.exists():
        ck = torch.load(path, map_location=DEVICE, weights_only=False)
        if ck["key"] == key and ck["finished"]:
            return _flow_from_checkpoint(ck), ck["history"]
    if not allow_training:
        raise FileNotFoundError(f"{path} is missing or unfinished; run the notebooks first")

    cols = CONTEXTS[context]
    x_all, c_all = split.tensors.log_flux, split.context(context)
    n = x_all.shape[0]
    config = dict(dim=x_all.shape[1], context_dim=len(cols), **ARCHITECTURE)

    torch.manual_seed(seed)
    flow = ConditionalRealNVP(**config).to(DEVICE)
    optimizer = torch.optim.Adam(flow.parameters(), lr=lr)
    total_steps = n_epochs * math.ceil(n / BATCH_SIZE)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: min(1.0, (s + 1) / WARMUP_STEPS) * 0.5 * (1 + np.cos(np.pi * min(1.0, s / total_steps))))

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    history = []
    for epoch in range(n_epochs):
        order = torch.randperm(n, device=DEVICE)
        running, n_batches = 0.0, 0
        for start in range(0, n, BATCH_SIZE):
            idx = order[start:start + BATCH_SIZE]
            x, c = x_all[idx], c_all[idx]
            if jitter:
                x = x + jitter * torch.randn_like(x)
            loss = -flow.log_prob(x, c).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(flow.parameters(), GRAD_CLIP)
            optimizer.step()
            scheduler.step()
            running += float(loss.detach())
            n_batches += 1
        row = {"epoch": epoch, "train_loss": running / n_batches}
        diverged = not math.isfinite(row["train_loss"])
        if monitor is not None and not diverged:
            scores = nll(flow, monitor, context)
            row.update(test_all=float(np.mean(scores)),
                       test_floor_free=float(np.mean(scores[monitor.floor_free])))
        history.append(row)
        finished = diverged or epoch + 1 == n_epochs
        torch.save({"key": key, "config": config, "state_dict": flow.state_dict(),
                    "normalizer_mean": normalizer.mean, "normalizer_std": normalizer.std,
                    "history": history, "finished": finished, "diverged": diverged}, path)
        if verbose:
            extra = "".join(f"  {k} {v:+.3f}" for k, v in row.items() if k.startswith("test"))
            print(f"epoch {epoch:2d}  train loss {row['train_loss']:+.3f}{extra}", flush=True)
        if diverged:
            break
    flow.eval()
    return flow, history


def save_learning_rate(lr: float, scores: dict) -> None:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    (CHECKPOINT_DIR / "learning_rate.json").write_text(
        json.dumps({"learning_rate": lr, "tuning_scores": scores}, indent=2))


def learning_rate() -> float:
    """Return the learning rate selected in train.ipynb."""
    path = CHECKPOINT_DIR / "learning_rate.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run train.ipynb first")
    return json.loads(path.read_text())["learning_rate"]


# ---------------------------------------------------------------------------
# Scores and samples
# ---------------------------------------------------------------------------


@torch.no_grad()
def nll(flow, split: Split, context: str = MAIN_CONTEXT, log_flux=None, batch_size=16384) -> np.ndarray:
    """Return the NLL of every record of `split`, in nats. When given, `log_flux` replaces
    the standardized spectra.
    """
    was_training = flow.training
    flow.eval()
    x = split.tensors.log_flux if log_flux is None else log_flux
    c = split.context(context)
    out = np.concatenate([-flow.log_prob(x[i:i + batch_size], c[i:i + batch_size]).double().cpu().numpy()
                          for i in range(0, x.shape[0], batch_size)])
    flow.train(was_training)
    return out


@torch.no_grad()
def sample(flow, context_rows: torch.Tensor, seed: int) -> torch.Tensor:
    """Draw one standardized sample per context row, with a fixed seed."""
    torch.manual_seed(seed)
    return flow.sample(context_rows)


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------


def ctheta_matrix(energy_ev) -> np.ndarray:
    """Return the matrix A of the smoothness penalty, C_sm(x) = x^T A x for x = log10 j,
    following eqs. (B.4) and (B.5) of Misyats et al. (2026) on the channel centre
    energies."""
    xi = np.log(np.asarray(energy_ev, dtype=np.float64))
    n = len(xi)
    slope = (np.diag(-1 / np.diff(xi)) @ np.eye(n - 1, n)
             + np.diag(1 / np.diff(xi)) @ np.eye(n - 1, n, k=1))
    second = (-np.eye(n - 2, n - 1) + np.eye(n - 2, n - 1, k=1)) @ slope
    return np.log(10.0) ** 2 * (second.T @ second) / (n - 2)


def ctheta_direct(log10_j, energy_ev) -> np.ndarray:
    """Return the smoothness penalty of Misyats et al. (2026), the mean squared difference
    of consecutive slopes of ln j against ln E.
    """
    xi = np.log(np.asarray(energy_ev, dtype=np.float64))
    ln_j = np.log(10.0) * np.asarray(log10_j, dtype=np.float64)
    slopes = np.diff(ln_j, axis=-1) / np.diff(xi)
    return np.mean(np.diff(slopes, axis=-1) ** 2, axis=-1)


def ctheta_nll(train_log10, test_log10, energy_ev, normalizer) -> np.ndarray:
    """Return the NLL of the test spectra under the smoothness penalty read as a Gaussian
    prior, in the units of the flow.

    exp(-lambda C_sm) is a zero-mean Gaussian of precision 2 lambda A on the 17 directions
    where A is positive, and lambda is fitted by maximum likelihood on the training
    spectra. The 2 directions where A is zero (the overall level and the tilt in ln E)
    receive the empirical Gaussian of the training spectra.
    """
    w, v = np.linalg.eigh(ctheta_matrix(energy_ev))
    informative = w > 1e-12
    u_train, u_test = train_log10 @ v, test_log10 @ v
    lam = informative.sum() / (2.0 * np.einsum("ni,i,ni->n", u_train, w, u_train).mean())
    mean0, std0 = u_train[:, ~informative].mean(0), u_train[:, ~informative].std(0)
    neg_log_p = (0.5 * np.log(2 * np.pi) * len(w)
                 - 0.5 * np.log(2 * lam * w[informative]).sum()
                 + lam * np.einsum("ni,i,ni->n", u_test[:, informative], w[informative], u_test[:, informative])
                 + np.log(std0).sum()
                 + ((u_test[:, ~informative] - mean0) ** 2 / (2 * std0 ** 2)).sum(1))
    # density of log10 j -> density of the standardized spectra
    return neg_log_p - np.log(normalizer.std.astype(np.float64)).sum()


def gaussian_nll(x_train, c_train, x_test, c_test, use_context: bool) -> np.ndarray:
    """Return the NLL of a Gaussian with full covariance, whose mean is linear in the
    context when use_context is set."""
    if use_context:
        design = np.hstack([c_train, np.ones((len(c_train), 1))])
        weights, *_ = np.linalg.lstsq(design, x_train, rcond=None)
        mean = np.hstack([c_test, np.ones((len(c_test), 1))]) @ weights
        residual = x_train - design @ weights
    else:
        mean = x_train.mean(0)[None, :]
        residual = x_train - mean
    dim = x_train.shape[1]
    chol = np.linalg.cholesky(np.cov(residual.T) + 1e-9 * np.eye(dim))
    r = np.linalg.solve(chol, (x_test - mean).T)
    return 0.5 * (r ** 2).sum(0) + np.log(np.diag(chol)).sum() + 0.5 * dim * np.log(2 * np.pi)


def baseline_scores(data, records: str = "floor_free") -> dict:
    """Return the test NLL of every record under the three baselines.

    With records="floor_free", the baselines are fitted on the floor-free training
    records and scored on the floor-free test records. With records="all", they are
    fitted and scored on all the records.
    """
    tr, te = data.train, data.test
    t_sel = tr.floor_free if records == "floor_free" else np.ones(len(tr), bool)
    v_sel = te.floor_free if records == "floor_free" else np.ones(len(te), bool)
    x_tr = tr.tensors.log_flux.cpu().numpy().astype(np.float64)[t_sel]
    c_tr = tr.tensors.context.cpu().numpy().astype(np.float64)[t_sel]
    x_te = te.tensors.log_flux.cpu().numpy().astype(np.float64)[v_sel]
    c_te = te.tensors.context.cpu().numpy().astype(np.float64)[v_sel]
    return {
        "smoothness penalty": ctheta_nll(data.normalizer.inverse_transform(x_tr), data.normalizer.inverse_transform(x_te),
                              data.energy_ev, data.normalizer),
        "Gaussian": gaussian_nll(x_tr, c_tr, x_te, c_te, use_context=False),
        "Gaussian + context": gaussian_nll(x_tr, c_tr, x_te, c_te, use_context=True),
    }
