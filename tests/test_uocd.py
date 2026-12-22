import pytest
import torch

from cwg_diff.core import _condition_standardizer_from_state
from cwg_diff.scale_shape import (
    SCALE_SHAPE_CONDITION_VERSION,
    ScaleShapeConditionStandardizer,
)


def test_new_training_preserves_raw_projector():
    stats = ScaleShapeConditionStandardizer(
        mean=torch.ones(1, 19, 1, 1),
        std=torch.full((1, 19, 1, 1), 0.01),
        source_split="synthetic_train",
    )
    saved = stats.state_dict()
    assert saved["encoding_version"] == SCALE_SHAPE_CONDITION_VERSION
    raw = torch.linspace(-10, 10, 2 * 19 * 3 * 4).view(2, 19, 3, 4)
    expected = ((raw - 1) / 0.01).clamp(-5, 5)
    restored = _condition_standardizer_from_state(saved, saved)
    result = restored.encode(raw)
    torch.testing.assert_close(result[:, :10], expected[:, :10])
    assert torch.equal(result[:, 10:], raw[:, 10:])

    # Loading stored normalization statistics must not change the encoder.
    tag = "trace_normalized_lift_plus_log_span_row_projector_v1"
    stored = dict(saved, encoding_version=tag)
    loaded = _condition_standardizer_from_state(stored, stored)
    assert torch.equal(loaded.encode(raw), result)
    assert loaded.state_dict()["encoding_version"] == SCALE_SHAPE_CONDITION_VERSION
    with pytest.raises(ValueError, match="encoding versions differ"):
        _condition_standardizer_from_state(stored, saved)
