"""Paired embedding drift diagnostics."""

import pytest
import torch

from hopfieldpc.drift import embedding_drift


def test_known_motion_and_no_autograd():
    x = torch.eye(2, requires_grad=True)
    before = x.detach().clone()
    metrics = embedding_drift(x, x.flip(0))
    assert metrics["mean_cosine"] == 0
    assert metrics["relative_l2"] == pytest.approx(2**0.5)
    assert metrics["rmse"] == 1
    assert metrics["mean_l2"] == pytest.approx(2**0.5)
    assert metrics["mean_norm_change"] == metrics["center_shift"] == 0
    assert embedding_drift(x, x + 3)["center_shift"] == pytest.approx(3 * 2**0.5)
    torch.testing.assert_close(x, before)


def test_no_movement_and_zero_norms():
    x = torch.tensor([[0.0, 0.0], [2.0, 0.0]])
    result = embedding_drift(x, x)
    assert result["undefined_cosines"] == 1
    assert result["mean_cosine"] == 1
    assert result["relative_l2"] == 0
    zero = embedding_drift(torch.zeros_like(x), x)
    assert zero["mean_cosine"] is None and zero["relative_l2"] is None


def test_invalid_embeddings():
    x = torch.eye(3)
    for invalid in [x[:1], x[0], x * float("nan"), x * float("inf")]:
        with pytest.raises(ValueError):
            embedding_drift(x, invalid)
    with pytest.raises(ValueError):
        embedding_drift(x[:0], x[:0])
    with pytest.raises(TypeError):
        embedding_drift(x.long(), x)
