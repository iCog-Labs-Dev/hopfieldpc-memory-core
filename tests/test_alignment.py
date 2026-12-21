"""Recovery, numerical stability and input contracts for embedding alignment."""

import pytest
import torch

from hopfieldpc import ProcrustesTransform, fit_procrustes


@pytest.mark.parametrize("mode", ["translation", "scale", "orthogonal", "similarity"])
def test_recovery_on_unseen_rows_and_center(mode):
    gen = torch.Generator().manual_seed(27)
    x = torch.randn(72, 8, generator=gen, dtype=torch.float64, requires_grad=True)
    q = torch.eye(8, dtype=x.dtype)
    if mode in ("orthogonal", "similarity"):
        q, _ = torch.linalg.qr(torch.randn(8, 8, generator=gen, dtype=x.dtype))
        if torch.linalg.det(q) > 0:
            q[:, 0].neg_()
    scale = 2.75 if mode in ("scale", "similarity") else 1.0
    shift = torch.randn(8, generator=gen, dtype=x.dtype)
    y = scale * (x @ q) + shift
    before = x.detach().clone()
    transform = fit_procrustes(x[:64], y[:64], mode=mode)
    assert isinstance(transform, ProcrustesTransform)
    assert transform.scale == pytest.approx(scale)
    torch.testing.assert_close(transform.rotation, q)
    torch.testing.assert_close(
        transform.rotation.T @ transform.rotation, torch.eye(8, dtype=x.dtype)
    )
    for source, expected in [(x[64:], y[64:]), (x[64], y[64])]:
        result = transform.apply(source)
        torch.testing.assert_close(result, expected, rtol=1e-12, atol=1e-12)
        assert not result.requires_grad
    torch.testing.assert_close(x, before, atol=0, rtol=0)
    assert not transform.source_mean.requires_grad
    assert not transform.rotation.requires_grad


def test_scale_is_fitted_without_rotation():
    x = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
    y = x @ torch.tensor([[2.0, -1.0], [1.0, 2.0]]) + 3
    assert fit_procrustes(x, y, mode="scale").scale == pytest.approx(2.0)
    assert fit_procrustes(x, y).scale == pytest.approx(5**0.5)
    with pytest.raises(ValueError, match="positive scale"):
        fit_procrustes(x, -x, mode="scale")


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_identity_preserves_dtype_and_device(dtype):
    x = torch.tensor([[300.0, 400.0], [-330.0, 200.0], [100.0, -80.0]], dtype=dtype)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = fit_procrustes(x, x).apply(x)
    torch.testing.assert_close(result, x)


@pytest.mark.parametrize("magnitude", [1e-200, 1e200])
def test_extreme_units(magnitude):
    x = (
        torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
        * magnitude
    )
    fit = fit_procrustes(x, 2 * x)
    torch.testing.assert_close(fit.apply(x) / magnitude, 2 * x / magnitude)


def test_degenerate_anchors():
    x = torch.arange(10, dtype=torch.float64).view(5, 2)
    with pytest.raises(ValueError, match="Rank-deficient"):
        fit_procrustes(x, x)
    with pytest.raises(ValueError, match="at least"):
        fit_procrustes(x[:2], x[:2])
    with pytest.raises(ValueError, match="variation"):
        fit_procrustes(x, torch.zeros_like(x))
    with pytest.raises(ValueError, match="variation"):
        fit_procrustes(torch.full_like(x, 0.1), x, mode="scale")
    translation = fit_procrustes(x[:1], x[:1] + 4, mode="translation")
    torch.testing.assert_close(translation.apply(x), x + 4)


def test_invalid_input_and_cast_overflow():
    x = torch.randn(8, 2)
    for other in (x[0], x[:1], x[:, :1], x[:0], x * float("inf"), x * float("nan")):
        with pytest.raises(ValueError):
            fit_procrustes(x, other)
    with pytest.raises(ValueError, match="nonempty"):
        fit_procrustes(x[:0], x[:0])
    with pytest.raises(TypeError):
        fit_procrustes(x, x.long())
    with pytest.raises(ValueError, match="mode"):
        fit_procrustes(x, x, mode="other")
    fit = fit_procrustes(x, x * 2)
    with pytest.raises(ValueError, match="shape"):
        fit.apply(torch.ones(2, 3))
    with pytest.raises(TypeError):
        fit.apply(x.long())
    with pytest.raises(FloatingPointError):
        fit.apply(torch.full((2,), 40000.0, dtype=torch.float16))
