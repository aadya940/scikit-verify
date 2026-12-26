"""Fancy-index assignment: both lanes must match NumPy.

An integer-array key selects a region whose shape generally differs
from the assigned value's shape. NumPy broadcasts the value to the
selection and walks the index arrays in C order. These tests trace the
assignment, compare the value lane against the untraced function, and
evaluate the traced formula at the trace inputs and at a second input
that stays on the same path.
"""

import inspect

import numpy as np
import pytest
import sympy

from skverify import Pair, to_sympy
from skverify.helpers import axis_idx

M = np.arange(12.0).reshape(3, 4)
IDX2D = np.array([[0, 1], [2, 1]])


def _evaluate(pair, arrays):
    """Evaluate ``pair.formula`` pointwise against named input arrays."""
    mapping = {}
    for name, arr in arrays.items():
        base = sympy.IndexedBase(name)
        arr = np.asarray(arr, dtype=float)
        for pos in np.ndindex(arr.shape):
            key = base[pos] if len(pos) > 1 else base[pos[0]]
            mapping[key] = float(arr[pos])
    value = np.asarray(pair.value, dtype=float)
    if value.ndim == 0:
        collapsed = pair.formula.doit().xreplace(mapping)
        return float(sympy.N(collapsed))
    letters = tuple(axis_idx(ax) for ax in range(value.ndim))
    out = np.empty(value.shape)
    for pos in np.ndindex(value.shape):
        point = pair.formula.subs(
            dict(zip(letters, pos, strict=True)), simultaneous=True
        )
        out[pos] = float(sympy.N(point.doit().xreplace(mapping)))
    return out


def _assert_matches(fn, args, alt=None):
    """Compare value lane and formula lane with NumPy on one or two inputs."""
    names = list(inspect.signature(fn).parameters)
    assert len(names) == len(args)

    def run(inputs):
        return fn(*[np.array(a, copy=True) for a in inputs])

    ref = np.asarray(run(args), dtype=float)
    out = to_sympy(fn, *[np.array(a, copy=True) for a in args])
    assert np.allclose(np.asarray(out.value, dtype=float), ref)
    assert np.allclose(_evaluate(out, dict(zip(names, args, strict=True))), ref)
    if alt is not None:
        assert len(names) == len(alt)
        alt_ref = np.asarray(run(alt), dtype=float)
        assert np.allclose(
            _evaluate(out, dict(zip(names, alt, strict=True))), alt_ref
        )
    return out


class TestColumnIndex:
    def test_scalar_broadcasts_over_columns(self):
        def f(m):
            m[:, [0, 2]] = 5.0
            return m

        _assert_matches(f, (M,), alt=(M * 2.0 + 1.0,))

    def test_per_column_values(self):
        V = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

        def f(m, v):
            m[:, [1, 3]] = v
            return m

        _assert_matches(f, (M, V), alt=(M + 1.0, V[::-1] * 3.0))

    def test_row_vector_broadcasts_down_rows(self):
        V = np.array([10.0, 20.0])

        def f(m, v):
            m[:, [0, 2]] = v
            return m

        _assert_matches(f, (M, V), alt=(M + 1.0, np.array([-1.0, -2.0])))

    def test_column_vector_broadcasts_across_columns(self):
        V = np.array([[10.0], [20.0], [30.0]])

        def f(m, v):
            m[:, [0, 2]] = v
            return m

        _assert_matches(f, (M, V), alt=(M + 1.0, V * 2.0))

    def test_single_row_broadcasts(self):
        V = np.array([[10.0, 20.0]])

        def f(m, v):
            m[:, [0, 2]] = v
            return m

        _assert_matches(f, (M, V), alt=(M + 1.0, np.array([[-5.0, 5.0]])))

    def test_duplicate_indices_last_write_wins(self):
        V = np.arange(9.0).reshape(3, 3)

        def f(m, v):
            m[:, [0, 0, 2]] = v
            return m

        _assert_matches(f, (M, V), alt=(M + 1.0, V + 100.0))

    def test_negative_indices(self):
        V = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

        def f(m, v):
            m[:, [-1, 0]] = v
            return m

        _assert_matches(f, (M, V), alt=(M + 1.0, V * 3.0))

    def test_shape_mismatch_refuses(self):
        def f(m, v):
            m[:, [0, 2]] = v
            return m

        with pytest.raises(ValueError, match="could not be broadcast"):
            to_sympy(f, M.copy(), np.array([10.0, 20.0, 30.0]))


class TestRowIndex:
    def test_short_key_broadcasts_row_vector(self):
        V = np.array([10.0, 20.0, 30.0, 40.0])

        def f(m, v):
            m[[0, 2]] = v
            return m

        _assert_matches(f, (M, V), alt=(M + 1.0, V * -1.0))

    def test_full_slice_broadcasts_row_vector(self):
        V = np.array([10.0, 20.0, 30.0, 40.0])

        def f(m, v):
            m[[0, 2], :] = v
            return m

        _assert_matches(f, (M, V), alt=(M + 1.0, V * -1.0))

    def test_per_row_values(self):
        V = np.arange(8.0).reshape(2, 4)

        def f(m, v):
            m[[0, 2], :] = v
            return m

        _assert_matches(f, (M, V), alt=(M + 1.0, V + 100.0))

    def test_column_vector_broadcasts_across_columns(self):
        V = np.array([[10.0], [20.0]])

        def f(m, v):
            m[[0, 2], :] = v
            return m

        _assert_matches(f, (M, V), alt=(M + 1.0, V * 2.0))

    def test_single_row_broadcasts(self):
        V = np.array([[10.0, 20.0, 30.0, 40.0]])

        def f(m, v):
            m[[0, 2], :] = v
            return m

        _assert_matches(f, (M, V), alt=(M + 1.0, V + 1.0))

    def test_duplicate_rows_last_write_wins(self):
        V = np.arange(12.0).reshape(3, 4) + 100.0

        def f(m, v):
            m[[0, 0, 2], :] = v
            return m

        _assert_matches(f, (M, V), alt=(M + 1.0, V * 2.0))

    def test_bad_shapes_raise_without_partial_write(self):
        m = Pair.array("m", M.copy())
        with pytest.raises(ValueError, match="could not be broadcast"):
            m[[0, 2], :] = np.zeros((4, 1))
        assert np.array_equal(m.value, M)
        # NumPy rejects a bare column-count vector for two selected rows.
        with pytest.raises(ValueError, match="could not be broadcast"):
            m[[0, 2], :] = np.zeros(2)
        assert np.array_equal(m.value, M)
        # Same guarantee for an index array on a trailing axis.
        m = Pair.array("m", M.copy())
        with pytest.raises(ValueError, match="could not be broadcast"):
            m[:, [0, 2]] = np.zeros(3)
        assert np.array_equal(m.value, M)

    def test_shape_mismatch_refuses_in_trace(self):
        def f(m, v):
            m[[0, 2], :] = v
            return m

        with pytest.raises(ValueError, match="could not be broadcast"):
            to_sympy(f, M.copy(), np.zeros(2))


class TestSelectedPositions:
    def test_single_value_broadcasts(self):
        V = np.array([7.0])

        def f(m, v):
            m[[0, 2], 1] = v
            return m

        _assert_matches(f, (M, V), alt=(M + 1.0, np.array([-7.0])))

    def test_per_position_values(self):
        V = np.array([7.0, 8.0])

        def f(m, v):
            m[[0, 2], 1] = v
            return m

        _assert_matches(f, (M, V), alt=(M + 1.0, np.array([-7.0, -8.0])))

    def test_int_then_index_array(self):
        V = np.array([7.0, 8.0])

        def f(m, v):
            m[1, [0, 2]] = v
            return m

        _assert_matches(f, (M, V), alt=(M + 1.0, np.array([-7.0, -8.0])))

    def test_two_index_arrays_single_value(self):
        V = np.array([7.0])

        def f(m, v):
            m[[0, 2], [1, 3]] = v
            return m

        _assert_matches(f, (M, V), alt=(M + 1.0, np.array([-7.0])))

    def test_two_index_arrays_per_position(self):
        V = np.array([7.0, 8.0])

        def f(m, v):
            m[[0, 2], [1, 3]] = v
            return m

        _assert_matches(f, (M, V), alt=(M + 1.0, np.array([-7.0, -8.0])))


class TestOneDimensional:
    def test_single_value_broadcasts_over_positions(self):
        A = np.arange(5.0)
        V = np.array([10.0])

        def f(a, v):
            a[[0, 2, 4]] = v
            return a

        _assert_matches(f, (A, V), alt=(A + 1.0, np.array([-10.0])))

    def test_duplicate_indices_last_write_wins(self):
        A = np.arange(5.0)
        V = np.array([10.0, 20.0, 30.0])

        def f(a, v):
            a[[0, 0, 2]] = v
            return a

        _assert_matches(f, (A, V), alt=(A + 1.0, V + 100.0))


class TestMultidimensionalIndex:
    def test_per_position_values(self):
        V = np.arange(16.0).reshape(2, 2, 4)

        def f(m, v):
            m[IDX2D] = v
            return m

        _assert_matches(f, (M, V), alt=(M + 1.0, V + 100.0))

    def test_row_broadcast(self):
        V = np.array([10.0, 20.0, 30.0, 40.0])

        def f(m, v):
            m[IDX2D] = v
            return m

        _assert_matches(f, (M, V), alt=(M + 1.0, V * -1.0))


class TestTrailingAxes:
    def test_short_key_pads_trailing_slices(self):
        W = np.arange(24.0).reshape(2, 3, 4)
        V = np.arange(16.0).reshape(2, 2, 4)

        def f(w, v):
            w[:, [0, 2]] = v
            return w

        _assert_matches(f, (W, V), alt=(W + 1.0, V + 100.0))

    def test_explicit_trailing_slice(self):
        W = np.arange(24.0).reshape(2, 3, 4)
        V = np.arange(16.0).reshape(2, 2, 4)

        def f(w, v):
            w[:, [0, 2], :] = v
            return w

        _assert_matches(f, (W, V), alt=(W + 1.0, V + 100.0))

    def test_short_row_key_pads_two_trailing_slices(self):
        W = np.arange(24.0).reshape(2, 3, 4)
        V = np.arange(24.0).reshape(2, 3, 4) + 100.0

        def f(w, v):
            w[[1, 0]] = v
            return w

        _assert_matches(f, (W, V), alt=(W + 1.0, V * 2.0))

    def test_leading_broadcast_axes_keep_their_place(self):
        # v broadcasts across the selected rows and the trailing axis
        W = np.arange(24.0).reshape(2, 3, 4)
        V = np.arange(3.0).reshape(1, 3, 1) + 10.0

        def f(w, v):
            w[[1, 0]] = v
            return w

        _assert_matches(f, (W, V), alt=(W + 1.0, V * 2.0))

    def test_middle_broadcast_axis_keeps_its_place(self):
        # v varies with the leading row axis and the trailing axis,
        # broadcasts across the two selected columns
        W = np.arange(24.0).reshape(2, 3, 4)
        V = np.arange(8.0).reshape(2, 1, 4) + 10.0

        def f(w, v):
            w[:, [0, 2], :] = v
            return w

        _assert_matches(f, (W, V), alt=(W + 1.0, V * 2.0))


class TestTracedIntegerKey:
    def test_argsort_key_broadcasts_row_vector(self):
        A = np.array([[3.0, 1.0, 2.0, 1.0],
                      [1.0, 5.0, 0.0, 2.0],
                      [2.0, 0.0, 4.0, 3.0]])
        V = np.array([10.0, 20.0, 30.0, 40.0])

        def f(m, v):
            m[np.argsort(m[:, 0])] = v
            return m

        # Same argsort path: first column still orders rows as [1, 2, 0].
        alt_m = np.array([[6.0, 1.0, 2.0, 1.0],
                          [2.0, 5.0, 0.0, 2.0],
                          [4.0, 0.0, 4.0, 3.0]])
        _assert_matches(f, (A, V), alt=(alt_m, V * 2.0))

    def test_argsort_key_per_row_values(self):
        A = np.array([[3.0, 1.0, 2.0, 1.0],
                      [1.0, 5.0, 0.0, 2.0],
                      [2.0, 0.0, 4.0, 3.0]])
        V = np.arange(12.0).reshape(3, 4) + 100.0

        def f(m, v):
            m[np.argsort(m[:, 0])] = v
            return m

        alt_m = np.array([[6.0, 1.0, 2.0, 1.0],
                          [2.0, 5.0, 0.0, 2.0],
                          [4.0, 0.0, 4.0, 3.0]])
        _assert_matches(f, (A, V), alt=(alt_m, V * 2.0))
