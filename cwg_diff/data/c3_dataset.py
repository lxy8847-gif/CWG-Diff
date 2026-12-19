"""Canonical C3 input from NumPy or a nine-plane float TIFF."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor


def _six_to_matrix(channels: Tensor) -> Tensor:
    if channels.ndim != 4 or channels.shape[1] != 6:
        raise ValueError(f"expected [N,6,H,W], got {tuple(channels.shape)}")
    n, _, h, w = channels.shape
    matrix = torch.zeros(n, h, w, 3, 3, dtype=channels.dtype)
    matrix[..., 0, 0] = channels[:, 0]
    matrix[..., 1, 1] = channels[:, 1]
    matrix[..., 2, 2] = channels[:, 2]
    matrix[..., 0, 1] = channels[:, 3]
    matrix[..., 0, 2] = channels[:, 4]
    matrix[..., 1, 2] = channels[:, 5]
    matrix[..., 1, 0] = matrix[..., 0, 1].conj()
    matrix[..., 2, 0] = matrix[..., 0, 2].conj()
    matrix[..., 2, 1] = matrix[..., 1, 2].conj()
    return matrix


def _canonicalize(array: np.ndarray, layout: str | None) -> Tensor:
    tensor = torch.from_numpy(np.asarray(array))
    if not tensor.is_complex():
        raise ValueError("C3 input must use a complex NumPy dtype")
    if layout is None:
        if tensor.ndim == 5 and tensor.shape[-2:] == (3, 3):
            layout = "NHW33"
        elif tensor.ndim == 5 and tensor.shape[1:3] == (3, 3):
            layout = "N33HW"
        elif tensor.ndim == 4 and tensor.shape[1] == 6:
            layout = "N6HW"
        else:
            raise ValueError(f"cannot infer C3 layout from {tuple(tensor.shape)}")
    if layout == "NHW33":
        canonical = tensor
    elif layout == "N33HW":
        canonical = tensor.permute(0, 3, 4, 1, 2)
    elif layout == "N6HW":
        canonical = _six_to_matrix(tensor)
    else:
        raise ValueError(f"unsupported C3 layout: {layout}")
    if canonical.shape[-2:] != (3, 3):
        raise ValueError("C3 matrices must be 3x3")
    return canonical.contiguous()


def validate_c3(c3: Tensor, atol: float = 1e-6) -> None:
    if not c3.is_complex() or c3.shape[-2:] != (3, 3):
        raise ValueError("C3 must be a complex [...,3,3] tensor")
    if not torch.isfinite(c3).all():
        raise ValueError("C3 contains NaN or Inf")
    residual = (c3 - c3.mH).abs().amax()
    scale = c3.abs().amax().clamp_min(1.0)
    if residual > atol * scale:
        raise ValueError("C3 input is not Hermitian")
    if torch.linalg.eigvalsh(0.5 * (c3 + c3.mH)).amin() < -atol * scale:
        raise ValueError("C3 input is not positive semidefinite")


def _read_c3_tiff(path: Path) -> Tensor:
    """Read one C3 image with 3 power planes and 3 real/imaginary pairs."""
    from PIL import Image, ImageSequence

    with Image.open(path) as image:
        if image.format != "TIFF" or image.n_frames != 9:
            raise ValueError("Expected a nine-plane float32 C3 TIFF")
        planes = []
        for page in ImageSequence.Iterator(image):
            if page.mode != "F":
                raise ValueError("Each C3 TIFF plane must contain float32 values")
            planes.append(np.asarray(page).copy())
    hh, hv, vv, r12, i12, r13, i13, r23, i23 = torch.from_numpy(np.stack(planes))
    channels = torch.stack((hh, hv, vv, r12 + 1j*i12, r13 + 1j*i13, r23 + 1j*i23))
    return _six_to_matrix(channels.unsqueeze(0))


def load_c3(
    path: str | Path,
    layout: str | None = None,
    dtype: torch.dtype = torch.complex64,
) -> Tensor:
    path = Path(path)
    if path.suffix.lower() in {".tif", ".tiff"}:
        c3 = _read_c3_tiff(path).to(dtype=dtype)
        validate_c3(c3)
        return c3
    if path.suffix == ".npy":
        array = np.load(path, allow_pickle=False)
    elif path.suffix == ".npz":
        archive = np.load(path, allow_pickle=False)
        if "c3" not in archive:
            raise ValueError("NPZ C3 file must contain key 'c3'")
        array = archive["c3"]
    else:
        raise ValueError("C3 input must be .tif, .npy or .npz")
    c3 = _canonicalize(array, layout).to(dtype=dtype)
    validate_c3(c3)
    return c3


def save_c3(path: str | Path, c3: Tensor) -> None:
    validate_c3(c3)
    path = Path(path)
    array = c3.detach().cpu().numpy()
    if path.suffix == ".npy":
        np.save(path, array)
    elif path.suffix == ".npz":
        np.savez_compressed(path, c3=array, layout="NHW33")
    else:
        raise ValueError("C3 output must be .npy or .npz")
