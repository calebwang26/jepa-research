"""Check the metrics on fake data where we know the right answer."""

import numpy as np
import torch

from jepa_research.metrics import dead_slots, effective_rank, linear_probe


def _latent_using_k_dims(n=2000, d=32, k=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    z = torch.zeros(n, d)
    z[:, :k] = torch.randn(n, k, generator=g)
    q, _ = torch.linalg.qr(torch.randn(d, d, generator=g))  # random rotation
    return z @ q


def test_effective_rank_counts_used_directions():
    # 5 equally used directions, hidden by a rotation: rank should be ~5, not 32
    assert abs(effective_rank(_latent_using_k_dims(k=5)) - 5) < 0.3
    assert abs(effective_rank(_latent_using_k_dims(k=20)) - 20) < 1.5


def test_effective_rank_total_collapse_is_zero():
    assert effective_rank(torch.ones(100, 8)) == 0.0


def test_dead_slots_found():
    z = torch.randn(1000, 10)
    z[:, [2, 7]] *= 1e-4
    out = dead_slots(z)
    assert out["n_dead"] == 2 and out["dead_idx"] == [2, 7]


def test_probe_reads_linear_info_and_control_is_zero():
    rng = np.random.default_rng(0)
    n, d = 3000, 16
    z = rng.normal(size=(n, d))
    y = z @ rng.normal(size=(d, 2)) + 0.01 * rng.normal(size=(n, 2))
    groups = np.repeat(np.arange(n // 20), 20)  # 150 "episodes" of 20 frames
    out = linear_probe(z, y, groups)
    assert min(out["test"]) > 0.99
    assert max(out["shuffled_control"]) < 0.05


def test_probe_fails_when_info_is_absent():
    rng = np.random.default_rng(1)
    n = 2000
    z = rng.normal(size=(n, 16))
    y = rng.normal(size=n)  # unrelated to z
    groups = np.repeat(np.arange(n // 20), 20)
    assert linear_probe(z, y, groups)["test"][0] < 0.05


def test_classification_probe_and_subgroups():
    rng = np.random.default_rng(2)
    n = 2000
    cue = rng.integers(0, 2, size=n)
    z = rng.normal(size=(n, 8))
    z[:, 0] += 3 * cue  # the cue is linearly readable from slot 0
    groups = np.repeat(np.arange(n // 10), 10)
    out = linear_probe(z, cue, groups, kind="classification", subgroups=cue)
    assert out["test"] > 0.9
    assert abs(out["shuffled_control"] - out["chance"]) < 0.1
    assert set(out["by_subgroup"]) == {"0", "1"}


def test_probe_drops_rows_with_missing_targets():
    rng = np.random.default_rng(3)
    n = 1000
    z = rng.normal(size=(n, 4))
    y = z[:, 0].copy()
    y[::50] = np.nan
    out = linear_probe(z, y, np.repeat(np.arange(n // 10), 10))
    assert out["n_dropped"] == 20 and out["test"][0] > 0.99
