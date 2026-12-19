import pytest
import torch

from cwg_diff.geometry.hermitian import (
    channels_to_hermitian,
    hermitian_to_channels,
)
from cwg_diff.geometry.hpd import (
    airm_distance_sq,
    ensure_hpd,
    matrix_exp_hermitian,
    matrix_log_hpd,
    riemannian_exp,
    riemannian_log,
)
from cwg_diff.geometry.normalization import ChannelStandardizer


def random_hpd(batch_shape=(2, 3, 4), dtype=torch.complex128):
    generator = torch.Generator().manual_seed(4)
    real = torch.randn(*batch_shape, 3, 3, generator=generator, dtype=torch.float64)
    imag = torch.randn(*batch_shape, 3, 3, generator=generator, dtype=torch.float64)
    a = (real + 1j * imag).to(dtype)
    eye = torch.eye(3, dtype=dtype)
    return a @ a.mH + 0.25 * eye


def test_hermitian_channels_round_trip():
    sigma = random_hpd()
    h = matrix_log_hpd(sigma)
    channels = hermitian_to_channels(h)
    assert channels.shape == (2, 9, 3, 4)
    recovered = channels_to_hermitian(channels)
    torch.testing.assert_close(recovered, h, rtol=1e-10, atol=1e-10)


def test_log_exp_round_trip_is_hpd():
    sigma = random_hpd()
    recovered = matrix_exp_hermitian(matrix_log_hpd(sigma))
    torch.testing.assert_close(recovered, sigma, rtol=1e-8, atol=1e-9)
    assert torch.linalg.eigvalsh(recovered).min() > 0


def test_ensure_hpd_loads_only_when_needed():
    sigma = random_hpd(batch_shape=(1, 1, 1))
    unchanged, loading = ensure_hpd(sigma, epsilon=1e-6)
    torch.testing.assert_close(unchanged, sigma)
    assert loading.item() == 0

    singular = sigma.clone()
    singular[..., 0, 0] = -1.0
    repaired, loading = ensure_hpd(singular, epsilon=1e-5)
    assert torch.linalg.eigvalsh(repaired).min() >= 1e-5 - 1e-10
    assert loading.item() > 0


def test_airm_distance_and_maps():
    sigma = random_hpd(batch_shape=(1, 2, 2))
    other = random_hpd(batch_shape=(1, 2, 2)) * 1.7
    zero = airm_distance_sq(sigma, sigma)
    torch.testing.assert_close(zero, torch.zeros_like(zero), atol=1e-10, rtol=0)
    torch.testing.assert_close(
        airm_distance_sq(sigma, other),
        airm_distance_sq(other, sigma),
        atol=1e-9,
        rtol=1e-9,
    )
    tangent = riemannian_log(sigma, other)
    recovered = riemannian_exp(sigma, tangent)
    torch.testing.assert_close(recovered, other, atol=1e-8, rtol=1e-8)


def test_airm_self_distance_is_stable_for_extreme_float32_log_spectrum():
    generator = torch.Generator().manual_seed(19)
    real = torch.randn(3, 3, generator=generator)
    imag = torch.randn(3, 3, generator=generator)
    eigenvectors = torch.linalg.qr((real + 1j * imag).to(torch.complex64)).Q
    log_eigenvalues = torch.tensor(
        [-37.67, -4.0, 20.23], dtype=torch.complex64
    )
    log_matrix = eigenvectors @ torch.diag(log_eigenvalues) @ eigenvectors.mH
    sigma = matrix_exp_hermitian(log_matrix).reshape(1, 1, 1, 3, 3)

    assert torch.linalg.eigvalsh(sigma).amin() > 0
    distance = airm_distance_sq(sigma, sigma)

    assert torch.isfinite(distance).all()
    torch.testing.assert_close(distance, torch.zeros_like(distance), atol=1e-3, rtol=0)


def test_riemannian_exp_preserves_hpd_after_large_scale_congruence():
    # This fixture reproduces the float32 scale separation seen during guided
    # sampling: the exact exponential-map result is HPD, but the final pair of
    # matrix multiplications can introduce a small negative eigenvalue.
    base = torch.tensor(
        [
            [20685790 + 0j, 21462098 - 5506025j, 2401745.75 + 2196421.5j],
            [21462098 + 5506025j, 23871190 + 0j, 1940919.25 + 2862168.75j],
            [2401745.75 - 2196421.5j, 1940919.25 - 2862168.75j, 543123.0625 + 0j],
        ],
        dtype=torch.complex64,
    )
    tangent = torch.tensor(
        [
            [-43592120 + 1j, -40736072 + 9800976j, -4725521 - 7082784.5j],
            [-40736068 - 9800973j, -39896640 - 0.5j, -2727080.5 - 7850714.5j],
            [-4725520 + 7082784j, -2727080.5 + 7850714j, -1561396.5 + 0j],
        ],
        dtype=torch.complex64,
    )

    result = riemannian_exp(base, tangent)

    assert torch.linalg.eigvalsh(result).amin() > 0


def test_channel_standardizer_requires_training_source():
    x = torch.randn(4, 9, 3, 3)
    standardizer = ChannelStandardizer.fit(x, source_split="synthetic_train")
    torch.testing.assert_close(
        standardizer.decode(standardizer.encode(x)), x, atol=1e-6, rtol=1e-6
    )
    with pytest.raises(ValueError, match="training split"):
        ChannelStandardizer.fit(x, source_split="airsar_external_test")
