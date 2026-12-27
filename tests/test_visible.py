import warnings

import numpy as np
import pytest

from arrays import zscore_rows


def test_zscore_rows_normal_case():
    x = np.array(
        [
            [2, 4, 6, 8],
            [10, 20, 30, 40],
            [-5, 0, 5, 10],
        ],
        dtype=float,
    )

    z = zscore_rows(x)

    assert z.shape == x.shape
    assert np.issubdtype(z.dtype, np.floating)
    assert z.mean(axis=1) == pytest.approx(np.zeros(x.shape[0]), abs=1e-7)
    assert z.std(axis=1, ddof=0) == pytest.approx(np.ones(x.shape[0]), abs=1e-7)


def test_zscore_rows_non_square_matrix():
    x = np.array(
        [
            [1.0, 2.0, 3.0, 4.0, 5.0],
            [10.0, 12.0, 15.0, 18.0, 20.0],
        ]
    )

    z = zscore_rows(x)

    expected = (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, ddof=0, keepdims=True)
    assert z.shape == (2, 5)
    assert z == pytest.approx(expected, abs=1e-7)


def test_zscore_rows_zero_variance_row():
    x = np.array(
        [
            [7.0, 7.0, 7.0, 7.0],
            [1.0, 3.0, 5.0, 7.0],
        ]
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        z = zscore_rows(x)

    assert len(caught) == 0
    assert np.all(np.isfinite(z))
    assert z[0].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert z[1].mean() == pytest.approx(0.0, abs=1e-7)
    assert z[1].std(ddof=0) == pytest.approx(1.0, abs=1e-7)