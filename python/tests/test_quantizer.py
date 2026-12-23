"""The Python face of int8 scalar quantization (ADR 0030): round trip within half a step, clamping counted, input
checked. The arithmetic itself is tested in C++ (tests/test_scalar_quantizer.cpp)."""
import numpy as np
import pytest

import vsearch


def test_round_trip_is_within_half_a_step_and_training_data_is_never_clamped():
    rng = np.random.default_rng(5)
    x = rng.normal(0, 3, size=(400, 24)).astype(np.float32)
    q = vsearch.ScalarQuantizer.train(x)
    codes, clamped = q.encode(x)
    assert codes.dtype == np.uint8 and codes.shape == x.shape and clamped == 0
    assert np.all(np.abs(q.decode(codes) - x) <= q.step / 2 * 1.0001 + 1e-6)
    assert np.allclose(q.lo, x.min(axis=0)) and np.allclose(q.step, (x.max(axis=0) - x.min(axis=0)) / 255)


def test_values_outside_the_range_are_clamped_and_counted():
    q = vsearch.ScalarQuantizer.train(np.array([[0.0], [255.0]], dtype=np.float32))
    codes, clamped = q.encode(np.array([[300.0], [-5.0], [255.4]], dtype=np.float32))
    assert codes.ravel().tolist() == [255, 0, 255] and clamped == 2


def test_bad_input_is_rejected_with_a_value_error():
    q = vsearch.ScalarQuantizer.train(np.ones((3, 4), dtype=np.float32))
    with pytest.raises(ValueError):
        q.encode(np.ones((2, 4)))  # float64
    with pytest.raises(ValueError):
        q.encode(np.ones((2, 5), dtype=np.float32))
    with pytest.raises(ValueError):
        q.decode(np.ones((2, 4), dtype=np.int32))
    with pytest.raises(ValueError):
        vsearch.ScalarQuantizer.train(np.array([[np.nan]], dtype=np.float32))
