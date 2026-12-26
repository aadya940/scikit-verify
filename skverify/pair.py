import numpy as np
import sympy

from .helpers import (
    _AXIS_SYMBOLS,
    axis_idx,
    normalize_key,
)
from .registry import (
    FUNCTION_TABLE,
    UFUNC_TABLE,
)

IDX = axis_idx(0)  # `i`

from .session import current as _session

# Historical aliases into the active TraceSession. These are the SAME
# list objects the session owns (cleared in place, never rebound), so
# long-standing imports keep observing live trace state.
_GUARDS = _session.guards
_OPAQUE = _session.opaque
_LOOP_EVENTS = _session.loop_events
_LOOP_STACK = _session.loop_stack



from .derivation import (  # noqa: F401  (historical import surface)
    _CLOSED_DUMMY,
    _STEP,
    _close_form,
    _context_of,
    _delta_steps,
    _fold_runs,
    _fold_seq,
    _fresh_name,
    _generalize,
    _group_tree,
    _items_of,
    _loop_end,
    _loop_iter,
    _merge_items,
    _self_reference,
)


class _FlatWriter:
    """Write-through stand-in for ndarray.flat on a traced array."""

    def __init__(self, pair):
        self._pair = pair

    def __getitem__(self, key):
        return self._pair.ravel()[key]

    def __setitem__(self, key, val):
        pair = self._pair
        shape = np.shape(pair.value)
        size = int(np.prod(shape))
        idxs = np.arange(size)[key]
        idxs = np.atleast_1d(idxs)
        vals = val
        for pos, idx in enumerate(idxs):
            multi = np.unravel_index(int(idx), shape)
            elem = (
                vals[pos]
                if isinstance(vals, Pair) and vals._axis_bounds
                else (
                    np.asarray(Pair._value_of(vals)).ravel()[pos]
                    if np.ndim(Pair._value_of(vals)) >= 1
                    else vals
                )
            )
            pair[multi if len(multi) > 1 else multi[0]] = elem

    def __iter__(self):
        r = self._pair.ravel()
        return iter(r[k] for k in range(int(np.size(r.value))))

    def __len__(self):
        return int(np.size(self._pair.value))


class CertificateText(str):
    """pretty() output: a plain string everywhere, LaTeX in notebooks.

    print() and str() behave as always; Jupyter finds _repr_latex_ and
    typesets the same rows as an aligned block. Oversized blocks fall
    back to text rather than freezing MathJax."""

    _latex = None

    def _repr_latex_(self):
        if self._latex and len(self._latex) < 200_000:
            return self._latex
        return None


class Pair:
    """Convert math and array style operations to SymPy
    expressions.
    """

    def __init__(self, value, formula, domain=None, steps=None):
        if formula is sympy.nan or formula is sympy.zoo:
            # 0/0 and x/0 sentinel arithmetic (incremental-variance
            # style): the value lane is genuinely nan/inf there, and
            # sympy's S.NaN detonates every later relational fold. An
            # inert named symbol carries the same information safely.
            formula = sympy.Symbol("NaN" if formula is sympy.nan else "zooInf", real=True)
        self.value = value  # the real ndarray/scalar, what executes
        self.formula = formula  # the sympy Expr, what it means
        # provenance is a DAG of parent Pairs; .steps flattens it on
        # demand, deduplicating shared ancestors. Two runs taking
        # different branches produce different steps, because different
        # ops ran.
        self._parents = tuple(steps or ())
        self._seq = _session.next_seq()  # creation order; keys into the loop event log
        # O(1) size estimate: parents' sizes sum (an overestimate under
        # sharing, which is the safe direction for a tripwire). Walking
        # the real tree would itself cost the blowup being detected.
        self._fsize = 1 + sum(
            getattr(x, "_fsize", 1) for x in self._parents
        )
        if _session.loop_stack:
            from .recurrence import register_pair

            register_pair(self)
        elif self._grown():
            # growth tripwire: an unrolling loop on the PLAIN path (no
            # markers, no folder) snowballs without bound. Blowup is a
            # wall like any other: raising sends the trace down the
            # instrumented retry, where loop markers fire and the
            # recurrence folder keeps formulas finite. The provenance
            # sum OVERESTIMATES under sharing, so the real size gets
            # one exact check before the wall fires.
            from .helpers import tree_nodes_capped

            limit = (
                200_000
                if getattr(_session, "instrumented", False)
                else 10_000
            )
            # size measured in tree nodes (~5 per op on measured
            # certificates): the tripwire needs magnitude, and
            # count_ops pays heavy per-node sympy machinery -- on the
            # DAG-shaped scatters this wall exists for, it is
            # exponential outright
            nodes = tree_nodes_capped(formula, 5 * limit)
            if nodes is not None:
                # false alarm, or already instrumented (nowhere to
                # route): recalibrate and let the honest size ride
                self._fsize = nodes // 5 + 1
            elif getattr(_session, "instrumented", False):
                raise NotImplementedError(
                    "formula grows without bound and the loop cannot "
                    "fold; the unrolled result would be unusable"
                )
            else:
                raise NotImplementedError(
                    "formula grows without bound (unrolled iteration); "
                    "retrying instrumented so the loop folds"
                )

        if domain is not None and len(domain) == 0:
            domain = None  # 0-d allocation: a scalar
        if domain is not None and not isinstance(domain[0], tuple):
            domain = (domain,)

        self._axis_bounds = domain  # for ndarray

    def _grown(self):
        from .recurrence import GROWTH_LIMIT

        return self._fsize > GROWTH_LIMIT

    def _repr_latex_(self):
        # Jupyter renders the formula as mathematics
        text = sympy.latex(self.formula)
        return f"$\\displaystyle {text}$"

    def __format__(self, spec):
        if not spec:
            return str(self)
        raise NotImplementedError(
            "formatting a traced value into a string discards the "
            "formula; format .value for display"
        )

    def __repr__(self):
        text = str(self.formula)
        if len(text) > 60:
            text = text[:57] + "..."
        if self._axis_bounds is None:
            return f"Pair({text})"
        return f"Pair({text}, domain={self.domain})"

    def _step_nodes(self):
        seen = set()
        out = []
        stack = [(self, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                out.append(node)
                continue
            if id(node) in seen:
                continue
            seen.add(id(node))
            stack.append((node, True))
            for parent in reversed(node._parents):
                stack.append((parent, False))
        return out

    @property
    def steps(self):
        return [n.formula for n in self._step_nodes()]

    def cse_steps(self):
        """The derivation with shared subexpressions named: a list of
        (t_k, expression) assignments and the steps rewritten in terms
        of them. Substituting the assignments back (in reverse order)
        reproduces .steps exactly; nothing is simplified away."""
        assignments, steps = sympy.cse(
            self.steps, symbols=sympy.numbered_symbols("t"), order="none"
        )
        return assignments, steps

    def derivation(self):
        """Human-readable derivation, complete under expansion.

        Steps referencing their predecessor show it as `prev`; runs of
        consecutive steps that are one template under an integer index
        fold to a single rule line, every member verified against the
        template (exact subs equality) before folding. Shared
        subexpressions are cse-named. Expanding rules and names back
        reproduces .steps exactly."""
        nodes = self._step_nodes()
        if _LOOP_EVENTS:
            # chronological order: execution order, and still topological
            # (parents are always stamped before their consumers)
            nodes = sorted(nodes, key=lambda n: n._seq)
            contexts = [_context_of(n._seq) for n in nodes]
            if any(contexts):
                deltas = _delta_steps([n.formula for n in nodes], nodes)
                return self._derivation_by_loops(deltas, contexts)
        deltas = _delta_steps([n.formula for n in nodes])
        k = _fresh_name("n", deltas)
        items = _fold_runs(deltas, k)  # (templates, start, blocks)

        flat = [t for ts, _, _ in items for t in ts]
        assignments, reduced = sympy.cse(
            flat, symbols=sympy.numbered_symbols("t"), order="none"
        )
        named = {sym for sym, _ in assignments}
        lines = [f"{sym} = {expr}" for sym, expr in assignments]
        pos = 0
        last_line = None
        for ts, start, blocks in items:
            body = reduced[pos : pos + len(ts)]
            pos += len(ts)
            if blocks > 1:
                stop = start + blocks * len(ts) - 1
                lines.append(f"steps {start}-{stop}, {k} = 0..{blocks - 1}:")
                lines.extend(f"  {expr}" for expr in body)
                last_line = None
                continue
            if body[0] in named or body[0] == last_line:
                continue
            if (
                isinstance(body[0], sympy.Indexed)
                and body[0].base == _STEP
            ):
                continue  # `step 6: step[5]` says nothing
            last_line = body[0]
            lines.append(f"step {start}: {body[0]}")
        final = reduced[-1]
        if items[-1][2] > 1:
            final = final.subs(k, items[-1][2] - 1)
        lines.append(f"result: {final}")
        return "\n".join(lines)

    def _derivation_by_loops(self, deltas, contexts):
        """Fold by the program's own loop structure: steps grouped by
        the (loop, iteration) context recorded at trace time, iteration
        bodies generalized against each other -- alignment comes from
        the AST, not pattern search."""
        ks = [_fresh_name("n", deltas)] + [
            sympy.Symbol(f"n{d}", integer=True) for d in range(2, 10)
        ]
        tree = _group_tree(list(zip(contexts, range(len(deltas)))), 0)
        items = _items_of(tree, deltas, ks, 0)
        items = _fold_seq(items, ks[0], unit="items")
        layout, exprs, _ = _merge_items(items)

        assignments, reduced = sympy.cse(
            exprs, symbols=sympy.numbered_symbols("t"), order="none"
        )
        lines = [f"{sym} = {expr}" for sym, expr in assignments]
        out = iter(reduced)
        for slot in layout:
            pad = "  " * slot[1]
            if slot[0] == "text":
                lines.append(pad + slot[2])
            else:
                lines.append(pad + str(next(out)))
        lines.append(f"result: {reduced[-1] if exprs else deltas[-1]}")
        return "\n".join(lines)

    @staticmethod
    def _steps_of(*operands):
        return tuple(x for x in operands if isinstance(x, Pair))

    @staticmethod
    def _formula_of(x):
        """Symbolic content of any operand; delegates to skverify.coercion."""
        from .coercion import formula_of

        return formula_of(x)

    @staticmethod
    def _domain_of(x):
        if isinstance(x, Pair):
            return x._axis_bounds  # canonical, always
        if isinstance(x, np.ndarray):
            return tuple((0, s) for s in x.shape)  # ndim > 1 handled too
        return None

    @property
    def domain(self):
        if self._axis_bounds is None:
            return None
        if len(self._axis_bounds) == 1:
            return self._axis_bounds[0]  # the 60's flat face
        return self._axis_bounds

    @staticmethod
    def _merge_domains(*domains):
        """Merge canonical axis tuples. None = scalar. Non-None domains
        must agree per axis; differing ranks are refused."""
        result = None
        for d in domains:
            if d is None:
                continue
            if result is None:
                result = d
                continue
            if len(d) != len(result):
                # (4, 7) meeting (7,): line the short one up against the
                # END of the long one and merge those axes
                short, long = sorted((d, result), key=len)
                head = long[: len(long) - len(short)]
                tail = long[len(long) - len(short) :]
                result = head + Pair._merge_axes(short, tail)
                continue
            result = Pair._merge_axes(d, result)
        return result

    @staticmethod
    def _merge_axes(d, result):
        merged = []
        for ax, (result_item, d_item) in enumerate(zip(result, d)):
            if d_item == result_item:
                merged.append(result_item)
            elif d_item == (0, 1):  # numpy broadcasting: extent 1 stretches
                merged.append(result_item)
            elif result_item == (0, 1):
                merged.append(d_item)
            else:
                raise ValueError(
                    f"domain mismatch at axis {ax}: {result_item} vs {d_item}"
                )
        return tuple(merged)


    @staticmethod
    def _defers(other):
        """Pair op object-array-of-Pairs: defer to numpy's object loop
        (elementwise dunders), the honest per-element route."""
        return (
            isinstance(other, np.ndarray)
            and other.dtype == object
            and any(isinstance(e, Pair) for e in other.ravel())
        )

    @staticmethod
    def _binary(inputs, fwd, rev, self):
        a, b = inputs
        return fwd(a, b) if a is self else rev(b, a)

    @staticmethod
    def _numeric(v, copy=True):
        """Plain-number object arrays -> float; delegates to skverify.coercion."""
        from .coercion import numeric

        return numeric(v, copy=copy)

    @staticmethod
    def _value_of(x):
        """Concrete numeric content; delegates to skverify.coercion."""
        from .coercion import value_of

        return value_of(x)

    @staticmethod
    def _shift_axes(formula, bounds, ndim):
        """Rename a lower-rank operand's letters to the trailing axes.

        v[i] (1 axis) meeting a 2-axis result: v runs along the last
        axis, so v[i] -> v[j].
        """
        if bounds is None:
            return formula  # scalar: no letters to move
        offset = ndim - len(bounds)
        if offset == 0:
            return formula
        index_map = {axis_idx(a): axis_idx(a + offset) for a in range(len(bounds))}
        # Capture avoidance: a reduced operand's formula may BIND one of
        # the target letters as a summation dummy (Sum(X[j, i], (j, ...))
        # renamed i -> j would capture). Alpha-rename colliding bound
        # dummies to fresh symbols first; bound names carry no meaning.
        targets = set(index_map.values())
        taken = {sym.name for sym in formula.atoms(sympy.Symbol)}
        alpha = {}
        for inner in formula.atoms(sympy.Sum):
            for lim in inner.limits:
                dummy = lim[0]
                if dummy in targets and dummy not in alpha:
                    k = 2
                    while f"{dummy.name}{k}" in taken:
                        k += 1
                    fresh = sympy.Symbol(f"{dummy.name}{k}", integer=True)
                    taken.add(fresh.name)
                    alpha[dummy] = fresh
        if alpha:
            formula = formula.xreplace(alpha)
        return formula.xreplace(index_map)

    @staticmethod
    def _is_condition(formula):
        # NOT isinstance(..., Boolean): sympy Symbols subclass Boolean
        return isinstance(
            formula,
            (
                sympy.core.relational.Relational,
                sympy.logic.boolalg.BooleanFunction,
                sympy.logic.boolalg.BooleanAtom,
            ),
        )

    @staticmethod
    def _bridge_numeric(formula):
        """Boolean entering arithmetic means 0/1, as in numpy:
        (u > 0).sum() counts, mask * u selects."""
        if Pair._is_condition(formula):
            if _piecewise_under_sum(formula):
                # sympy's Piecewise ctor hoists conditions through Sum
                # bounds (even with evaluate=False), leaking the bound
                # index -- a wrong formula. Refuse until fixed upstream.
                raise NotImplementedError(
                    "condition over a Sum of Piecewise: sympy rewrites "
                    "this incorrectly; restructure or use .value"
                )
            return sympy.Piecewise((1, formula), (0, True))
        return formula

    @staticmethod
    def _broadcast(a, b, bridge=True):
        """Formulas + merged bounds for a binary op.

        u (4x7) + v (7):  u[i, j] + v[j],  bounds ((0, 4), (0, 7))
        bridge=False (mask algebra, comparisons) keeps Booleans raw.
        """
        if isinstance(a, (list, tuple)):
            a = np.asarray(a)  # numpy coerces sequence operands
        if isinstance(b, (list, tuple)):
            b = np.asarray(b)
        bounds_a, bounds_b = Pair._domain_of(a), Pair._domain_of(b)
        merged = Pair._merge_domains(bounds_a, bounds_b)
        formula_a = Pair._formula_of(a)
        formula_b = Pair._formula_of(b)
        if merged is not None:
            formula_a = Pair._shift_axes(formula_a, bounds_a, len(merged))
            formula_b = Pair._shift_axes(formula_b, bounds_b, len(merged))
            formula_a = Pair._pin_ones(formula_a, bounds_a, merged)
            formula_b = Pair._pin_ones(formula_b, bounds_b, merged)
        if bridge:
            formula_a = Pair._bridge_numeric(formula_a)
            formula_b = Pair._bridge_numeric(formula_b)
        return formula_a, formula_b, merged

    @staticmethod
    def _pin_ones(formula, bounds, merged):
        """A broadcast extent-1 axis has one valid index: after axis
        alignment its letter reads 0, whatever the merged extent is."""
        if bounds is None:
            return formula
        offset = len(merged) - len(bounds)
        subs = {}
        for ax, (lo, hi) in enumerate(bounds):
            m_lo, m_hi = merged[ax + offset]
            if hi - lo == 1 and m_hi - m_lo != 1:
                subs[axis_idx(ax + offset)] = sympy.Integer(0)
        return formula.subs(subs, simultaneous=True) if subs else formula

    def _remap(self, value, index_map, axis_bounds):
        """Implements infrastructure for array methods where
        indexes are remapped from old to new using `index_map`.

        For example:
        index_map = {i: j, j: i} for a transpose operation.

        _axis_bounds are reversed in order the transpose operation for example.
        """
        sym_map = {}
        for old_sym, expr in index_map.items():
            expr = sympy.sympify(expr)
            if not expr.free_symbols <= set(_AXIS_SYMBOLS):  # pragma: no cover
                # unreachable: all internal callers pass axis-symbol maps
                raise NotImplementedError(
                    f"index map {old_sym} -> {expr} is not an index expression"
                )
            if not expr.is_integer and not all(  # pragma: no cover
                expr.diff(s).is_Integer for s in expr.free_symbols
            ):
                # unreachable: all internal callers pass affine maps
                raise NotImplementedError(
                    f"index map {old_sym} -> {expr} is not affine"
                )
            sym_map[old_sym] = expr
        from .helpers import swap_probes

        # atomic Symbol keys: one structural pass IS simultaneous, and
        # the memo keeps DAG-shaped formulas linear where sympy's
        # subs(simultaneous=True) walks them as exponential trees
        formula = swap_probes(self.formula, sym_map, axis_idx(0))
        out = Pair(value, formula, domain=axis_bounds or None, steps=(self,))
        # pure axis permutations (transpose, rollaxis) are invertible
        # views in numpy: remember the parent so in-place writes on the
        # view can notify it
        perm = Pair._as_permutation(index_map, len(axis_bounds or ()))
        if perm is not None and self._axis_bounds is not None:
            # a permutation VIEW must cover the whole parent: a
            # windowed slice can produce an identity index map with
            # smaller extents, and that is a copy, not a view
            p_ext = [hi - lo for lo, hi in self._axis_bounds]
            v_ext = [hi - lo for lo, hi in (axis_bounds or ())]
            if len(p_ext) == len(v_ext) and all(
                p_ext[old] == v_ext[perm[old]] for old in range(len(p_ext))
            ):
                out._alias_parent = (self, perm)
        return out

    @staticmethod
    def _as_permutation(index_map, ndim):
        """index_map as an axis permutation, or None.

        {} with matching ndim is the identity; {i: j, j: i} is a swap.
        perm[new_axis] = old_axis, numpy transpose convention."""
        if ndim == 0:
            return None
        perm = list(range(ndim))
        for old_sym, expr in index_map.items():
            try:
                old_ax = _AXIS_SYMBOLS.index(old_sym)
                new_ax = _AXIS_SYMBOLS.index(expr)
            except (ValueError, TypeError):
                return None
            if old_ax >= ndim or new_ax >= ndim:
                return None
            perm[old_ax] = new_ax
        if sorted(perm) != list(range(ndim)):
            return None
        return tuple(perm)

    def _getitem_nd(self, key):
        # u[1:, 2] on a 4x7 array -> entries ((1, 4), 2)
        entries = normalize_key(key, tuple(hi - lo for lo, hi in self._axis_bounds))
        index_map, new_bounds = {}, []
        for ax, entry in enumerate(entries):
            sym = axis_idx(ax)
            if isinstance(entry, tuple):
                # u[1:]   : u[i] -> u[i + 1]      4 rows -> 3 rows
                # u[::2]  : u[i] -> u[2*i]        5 -> 3
                # u[::-1] : u[i] -> u[4 - i]      5 -> 5
                # Survivors take the letter of their RESULT position, so that
                # letter k always means axis k:  u[2, 1:] -> u[2, i + 1], not j
                start, stop, step = entry
                new_sym = axis_idx(len(new_bounds))
                index_map[sym] = step * new_sym + start
                count = max(0, -(-(stop - start) // step))  # ceil for +/- step
                new_bounds.append((0, count))
            else:
                # u[2] : u[i, j] -> u[2, i], row axis gone, survivor renamed
                index_map[sym] = sympy.Integer(entry)
        value = self.value[key]
        if isinstance(value, np.ndarray):
            # slices COPY, deliberately unlike numpy. Shared buffers
            # were tried (2026-08-21): a parent write after slicing
            # then updates the view's values while its formula stays a
            # snapshot -- two-lane divergence, caught by the
            # value-semantic pin. Aliasing needs child notification;
            # until that session, copies keep the lanes honest and
            # the neutrality check refuses the library idioms that
            # need true aliasing (scale's Xr -= mean_).
            value = value.copy()
        result = self._remap(
            value=value,  # raw key: numpy interprets it independently
            index_map=index_map,
            axis_bounds=tuple(new_bounds),  # u[2, 3] -> (), remap makes it scalar
        )
        if all(isinstance(e, tuple) for e in entries):
            # chained writes (dk[1:-1][mask] = v) must reach the parent:
            # remember where this slice came from
            result._slice_of = (self, entries)
        return result

    @staticmethod
    def _scatter_piecewise(*pieces):
        """A scatter's Piecewise, built unevaluated when the ctor's
        piecewise_fold would rebuild relations against NaN branches
        (zero-scale placeholders) or hoist Sum-bound conditions."""
        hazard = any(
            sympy.sympify(part).has(sympy.nan)
            or _piecewise_under_sum(sympy.sympify(part))
            for expr, cond in pieces
            for part in (expr, cond)
        )
        if hazard:
            return sympy.Piecewise(*pieces, evaluate=False)
        return sympy.Piecewise(*pieces)

    def __setitem__(self, key, val):
        # u[2:5] = v: the formula becomes a scatter, old rule outside the
        # written region, the value's rule (re-indexed) inside it
        if self._axis_bounds is None:
            mask_key = (
                isinstance(key, (Pair, np.ndarray, bool, np.bool_))
                and np.size(Pair._value_of(key)) == np.size(self.value)
                and np.asarray(Pair._value_of(key)).dtype.kind == "b"
            )
            if mask_key and not np.any(np.asarray(Pair._value_of(key))):
                return  # all-false mask: no write
            if (
                key is Ellipsis
                or (isinstance(key, tuple) and key == ())
                or mask_key
                or (
                    np.ndim(self.value) == 1
                    and np.size(self.value) == 1
                    and key in (0, -1)
                )
            ):
                # full overwrite of a scalar/size-1: the new value
                # REPLACES both lanes, prior recorded in provenance
                v = Pair._value_of(val)
                prior = self.formula
                self.value = np.asarray(v) if np.ndim(self.value) else v
                self.formula = Pair._formula_of(val)
                self._record_write(prior, val)
                return
            raise TypeError("scalar Pair does not support item assignment")

        origin = getattr(self, "_slice_of", None)
        if origin is not None:
            # write-through: translate this write onto the parent so the
            # chained idiom dk[1:-1][mask] = v stays correct
            parent, entries = origin
            parent[Pair._compose_key(entries, key, self)] = val
            self.__dict__["_slice_of"] = None  # local write follows below

        def is_idx_arr(k):
            return (
                isinstance(k, (list, np.ndarray))
                and np.asarray(k).dtype.kind in "iu"
                and np.asarray(k).ndim >= 1
            )

        parts = key if isinstance(key, tuple) else (key,)
        if (
            len(parts) == 1
            and isinstance(parts[0], np.ndarray)
            and parts[0].dtype == bool
        ):
            # concrete boolean mask with any value shape: the selected
            # positions are trace facts; decompose into scalar writes
            positions = np.nonzero(parts[0])
            parts = (positions[0],) if len(positions) == 1 else positions
        lengths_all = tuple(hi - lo for lo, hi in self._axis_bounds)

        def is_full_slice(k, ax):
            return isinstance(k, slice) and k.indices(lengths_all[ax]) == (
                0,
                lengths_all[ax],
                1,
            )

        def scatter_fancy(positions, sel_shape, target_at, sel_key_at):
            """Write a broadcast value through a fancy-index key.

            NumPy broadcasts the assigned value to the shape of the
            selected region and walks the index arrays in C order.
            Decomposition per position still goes through the ordinary
            scatter machinery, but each slab gets the value slice that
            lands on it -- val[k_pos] is only right when the fancy axis
            leads and the value carries one entry per position.
            """
            val_arr = np.asarray(Pair._value_of(val))
            try:
                wide = np.broadcast_to(val_arr, sel_shape)
            except ValueError:
                raise ValueError(
                    f"shape mismatch: value array of shape {val_arr.shape} "
                    f"could not be broadcast to indexing result of shape "
                    f"{sel_shape}"
                ) from None
            val_pair = val if isinstance(val, Pair) else None
            if val_pair is not None and val_pair.shape != sel_shape:
                from .maps.numpy import _broadcast_to

                val_pair = _broadcast_to(val_pair, sel_shape)
            for pos in positions:
                sel_key = sel_key_at(pos)
                if val_pair is None:
                    sub = wide[sel_key]
                else:
                    # The Pair now has selection axes; index the
                    # positions the array key selects and keep the
                    # slab axes whole.
                    sub = val_pair[sel_key]
                target = target_at(pos)
                self[target if len(target) > 1 else target[0]] = sub

        if (
            sum(is_idx_arr(k) for k in parts) == 1
            and any(
                is_full_slice(k, i) for i, k in enumerate(parts)
            )
            and all(
                is_idx_arr(k) or is_full_slice(k, i)
                for i, k in enumerate(parts)
            )
        ):
            # one index array among full slices: the index array's
            # shape replaces its axis in the selection, so e.g.
            # m[:, cols] selects shape (rows, len(cols))
            ax = next(i for i, k in enumerate(parts) if is_idx_arr(k))
            idx = np.asarray(parts[ax])
            sel_shape = (
                tuple(self.shape[:ax])
                + idx.shape
                + tuple(self.shape[ax + 1 :])
            )

            def target_at(p, ax=ax, idx=idx):
                target = [
                    int(idx[p]) if i == ax else parts[i]
                    for i in range(len(parts))
                ]
                return tuple(target) + (slice(None),) * (
                    self.ndim - len(target)
                )

            def sel_key_at(p, ax=ax):
                key = [slice(None)] * len(sel_shape)
                for k, coord in enumerate(p):
                    key[ax + k] = int(coord)
                return tuple(key)

            scatter_fancy(
                np.ndindex(idx.shape), sel_shape, target_at, sel_key_at
            )
            return
        if any(is_idx_arr(k) for k in parts) and all(
            is_idx_arr(k) or isinstance(k, (int, np.integer)) for k in parts
        ):
            # scatter through index arrays: concrete positions, so
            # decompose into slab writes (p[rows, cols] = v)
            arrays = np.broadcast_arrays(
                *[np.asarray(k) for k in parts if is_idx_arr(k)]
            )
            it = iter(arrays)
            part_vals = [
                next(it) if is_idx_arr(k) else int(k) for k in parts
            ]
            bcast_shape = arrays[0].shape
            sel_shape = bcast_shape + tuple(self.shape[len(parts) :])

            def target_at(p, part_vals=part_vals):
                target = tuple(
                    int(v[p]) if is_idx_arr(k) else v
                    for k, v in zip(parts, part_vals, strict=True)
                )
                return target + (slice(None),) * (self.ndim - len(target))

            def sel_key_at(p):
                return tuple(p) + (slice(None),) * (
                    len(sel_shape) - len(bcast_shape)
                )

            scatter_fancy(
                np.ndindex(bcast_shape), sel_shape, target_at, sel_key_at
            )
            return
        if isinstance(key, Pair):
            if Pair._is_condition(key.formula):
                if isinstance(val, (Pair, np.ndarray)) and np.ndim(Pair._value_of(val)):
                    # concrete mask, array value: positions are trace
                    # facts, conditions become per-position guards, and
                    # the write decomposes scalar by scalar
                    mask = np.asarray(key.value, dtype=bool)
                    selected = np.nonzero(mask)[0]
                    n_val = np.size(Pair._value_of(val))
                    if n_val != selected.size:
                        raise ValueError(
                            f"NumPy boolean array indexing assignment "
                            f"cannot assign {n_val} input values to the "
                            f"{selected.size} output values where the mask is true"
                        )
                    sym = axis_idx(0)
                    for pos in range(mask.size):
                        cond = key.formula.subs(sym, pos)
                        _GUARDS.append(cond if mask[pos] else sympy.Not(cond))
                    for k, pos in enumerate(selected):
                        self[int(pos)] = val[k]
                    return
                self.value[key.value] = Pair._value_of(val)
                prior = self.formula
                self.formula = Pair._scatter_piecewise(
                    (Pair._formula_of(val), key.formula), (prior, True)
                )
                self._record_write(prior, key, val)
                return
            kv = np.asarray(key.value)
            if kv.dtype.kind in "iu" or (
                kv.dtype.kind == "f" and np.all(kv == np.round(kv))
            ):
                # a traced index (vector or scalar): the positions are
                # concrete trace facts (argsort outputs and friends)
                if kv.ndim == 0:
                    self[int(kv)] = val
                else:
                    self[kv.astype(int)] = val
                return
            raise NotImplementedError("only boolean Pair keys are supported")

        lengths = tuple(hi - lo for lo, hi in self._axis_bounds)
        entries = normalize_key(key, lengths)
        seq = None
        if isinstance(val, (tuple, list)):
            seq = list(val)
        elif isinstance(val, np.ndarray) and val.dtype == object:
            seq = list(val.ravel())
        if seq is not None:
            # a sequence of traced scalars: decompose into scalar writes
            axes_ranges = []
            for ax, entry in enumerate(entries):
                if isinstance(entry, tuple):
                    start, stop, step = entry
                    axes_ranges.append(range(start, stop, step))
                else:
                    axes_ranges.append(range(entry, entry + 1))
            positions = list(np.ndindex(*[len(r) for r in axes_ranges]))
            if len(positions) != len(seq):
                raise NotImplementedError(
                    "assigned sequence length must match the region"
                )
            for pos, elem in zip(positions, seq):
                concrete = tuple(axes_ranges[ax][p] for ax, p in enumerate(pos))
                self[concrete if len(concrete) > 1 else concrete[0]] = elem
            return
        val_formula = Pair._formula_of(val)
        condition = []
        val_map = {}
        val_rank = 0
        for ax, entry in enumerate(entries):
            sym = axis_idx(ax)
            if isinstance(entry, tuple):
                start, stop, step = entry
                if step != 1:
                    # strided write (A.flat[::n+1] = diag): membership
                    # is Mod(i - start, step) == 0 within the range
                    condition.append(sympy.Ge(sym, start))
                    condition.append(sympy.Lt(sym, stop))
                    condition.append(
                        sympy.Eq(sympy.Mod(sym - start, step), 0)
                    )
                    val_map[axis_idx(val_rank)] = (sym - start) / step
                    val_rank += 1
                    continue
                if not (start == 0 and stop == lengths[ax]):
                    condition.append(sympy.Ge(sym, start))
                    condition.append(sympy.Lt(sym, stop))
                val_map[axis_idx(val_rank)] = sym - start
                val_rank += 1
            else:
                condition.append(sympy.Eq(sym, entry))
        if isinstance(val, Pair) and val._axis_bounds is not None:
            if len(val._axis_bounds) != val_rank:
                raise NotImplementedError(
                    "assigned value rank must match the sliced region"
                )
            val_formula = val_formula.subs(
                {k: v for k, v in val_map.items()}, simultaneous=True
            )
        self.value[key] = Pair._value_of(val)
        prior = self.formula
        if condition:
            self.formula = Pair._scatter_piecewise(
                (val_formula, sympy.And(*condition)), (prior, True)
            )
        else:
            self.formula = val_formula
        self._record_write(prior, val)

    @staticmethod
    def _compose_key(entries, key, view):
        """Map a key on the sliced view to the parent's coordinates:
        entry (start, stop, step) turns index i into start + step*i."""
        parts = key if isinstance(key, tuple) else (key,)
        if any(p is Ellipsis for p in parts):
            i = next(i for i, p in enumerate(parts) if p is Ellipsis)
            fill = (slice(None),) * (len(entries) - (len(parts) - 1))
            parts = parts[:i] + fill + parts[i + 1 :]
        parts = parts + (slice(None),) * (len(entries) - len(parts))
        out = []
        for _ax, (entry, k) in enumerate(zip(entries, parts)):
            start, stop, step = entry
            length = len(range(start, stop, step))
            if isinstance(k, (int, np.integer)):
                out.append(start + step * int(k))
            elif isinstance(k, slice):
                a, b, c = k.indices(length)
                out.append(slice(start + step * a, start + step * b, step * c))
            elif isinstance(k, np.ndarray) and k.dtype == bool:
                out.append(start + step * np.nonzero(k)[0])
            elif isinstance(k, Pair) and Pair._is_condition(k.formula):
                mask = np.asarray(k.value, dtype=bool)
                out.append(start + step * np.nonzero(mask)[0])
            elif isinstance(k, (list, np.ndarray)):
                out.append(start + step * np.asarray(k, dtype=int))
            else:
                raise NotImplementedError(
                    "write-through slice: unsupported sub-key"
                )
        return tuple(out) if len(out) > 1 else out[0]

    def _record_write(self, prior_formula, *operands):
        # an in-place write mutates formula; the pre-write state becomes
        # a parent node so the DAG keeps the whole derivation
        prior = Pair(self.value, prior_formula, self._axis_bounds, steps=self._parents)
        self._parents = (prior,) + Pair._steps_of(*operands)
        self._seq = _session.next_seq()  # the write happened NOW; creation seq is stale

    def tocsc(self):
        # a traced sparse matrix lives DENSE in the value lane: storage
        # format is bookkeeping, not mathematics
        return self

    def tocsr(self):
        return self

    def diagonal(self, offset=0):
        """The k-th diagonal as a 1-D Pair: a structured gather."""
        from .helpers import axis_idx

        off = int(offset)
        value = np.diagonal(np.asarray(self.value), off).copy()
        i0 = axis_idx(0)
        I, J = axis_idx(0), axis_idx(1)  # noqa: E741  (matrix convention)
        row = i0 + (-off if off < 0 else 0)
        col = i0 + (off if off > 0 else 0)
        # two fresh dummies, one per axis, replaced SIMULTANEOUSLY:
        # row and col are both expressions in the axis-0 symbol, so
        # any sequential substitution cross-contaminates
        tr, tc = sympy.Dummy("diag_r"), sympy.Dummy("diag_c")
        formula = self.formula.xreplace({I: tr, J: tc})
        formula = formula.xreplace({tr: row, tc: col})
        return Pair(
            value,
            formula,
            ((0, int(value.shape[0])),),
            steps=(self,),
        )

    def transpose(self, axes=None):
        # u (4x7), u.T: u[i, j] -> u[j, i], bounds ((0,4),(0,7)) -> ((0,7),(0,4))
        # axes=(2,0,1) on 3-D: result position k reads old axis axes[k]
        if self._axis_bounds is None or len(self._axis_bounds) == 1:
            return self  # scalars and 1-D: transpose is a no-op, like numpy
        ndim = len(self._axis_bounds)
        if axes is None:
            axes = tuple(reversed(range(ndim)))
        index_map = {
            axis_idx(old_ax): axis_idx(new_pos) for new_pos, old_ax in enumerate(axes)
        }
        return self._remap(
            value=self.value.transpose(axes),
            index_map=index_map,
            axis_bounds=tuple(self._axis_bounds[old_ax] for old_ax in axes),
        )

    @property
    def T(self):
        return self.transpose()

    def reshape(self, shape, *rest):
        if rest:
            shape = (shape, *rest)
        if isinstance(shape, (int, np.integer)):
            shape = (int(shape),)
        shape = tuple(int(n) for n in shape)
        current = tuple(hi - lo for lo, hi in (self._axis_bounds or ()))
        target = np.reshape(np.empty(current), shape).shape  # resolves -1
        if target == current:
            return self
        if tuple(n for n in target if n != 1) == tuple(
            n for n in current if n != 1
        ):
            # only extent-1 axes inserted/removed: layout preserved.
            # y (n,) -> (n, 1): old letters move to the surviving axes,
            # dropped extent-1 axes pin to index 0
            survivors = iter(
                ax for ax, n in enumerate(target) if n != 1
            )
            index_map = {}
            for old_ax, n in enumerate(current):
                if n == 1:
                    index_map[axis_idx(old_ax)] = sympy.Integer(0)
                else:
                    index_map[axis_idx(old_ax)] = axis_idx(next(survivors))
            return self._remap(
                value=self.value.reshape(shape).copy(),
                index_map=index_map,
                axis_bounds=tuple((0, n) for n in target),
            )
        # layout-changing reshape, C order: EXACT index arithmetic.
        # The flat position of new index (i0..ip) decomposes into the
        # old shape's indices by floor/Mod -- (n, m) raveled puts old
        # (i, j) at k = m*i + j, so i = k//m and j = Mod(k, m).
        old_shape = current
        new_shape = target
        flat = sympy.Integer(0)
        stride = 1
        for ax in reversed(range(len(new_shape))):
            flat = flat + axis_idx(ax) * stride
            stride *= int(new_shape[ax])
        index_map = {}
        stride = 1
        for ax in reversed(range(len(old_shape))):
            index_map[axis_idx(ax)] = sympy.Mod(
                sympy.floor(flat / stride), int(old_shape[ax])
            )
            stride *= int(old_shape[ax])
        return self._remap(
            value=np.ascontiguousarray(self.value).reshape(shape).copy(),
            index_map=index_map,
            axis_bounds=tuple((0, int(n)) for n in new_shape),
        )

    def __add__(self, other):
        if Pair._defers(other):
            return NotImplemented
        mine, theirs, merged = Pair._broadcast(self, other)
        return Pair(
            value=self.value + Pair._value_of(other),
            formula=mine + theirs,  # sympy dunder does the rest
            domain=merged,
            steps=Pair._steps_of(self, other),
        )

    def __radd__(self, other):
        if Pair._defers(other):  # pragma: no cover
            # unreachable: numpy dispatches an object-array-of-Pairs
            # element-wise before any reflected dunder is reached
            return NotImplemented  # handles  2 + u
        return self.__add__(other)

    def __sub__(self, other):
        if Pair._defers(other):
            return NotImplemented
        mine, theirs, merged = Pair._broadcast(self, other)
        return Pair(
            value=self.value - Pair._value_of(other),
            formula=mine - theirs,
            domain=merged,
            steps=Pair._steps_of(self, other),
        )

    def __rsub__(self, other):
        if Pair._defers(other):  # pragma: no cover
            # unreachable: object-array-of-Pairs dispatches element-wise
            return NotImplemented  # handles  2 - u   (order matters!)
        mine, theirs, merged = Pair._broadcast(self, other)
        return Pair(
            value=Pair._value_of(other) - self.value,
            formula=theirs - mine,
            domain=merged,
            steps=Pair._steps_of(self, other),
        )

    def __mul__(self, other):
        if Pair._defers(other):
            return NotImplemented
        mine, theirs, merged = Pair._broadcast(self, other)
        return Pair(
            value=self.value * Pair._value_of(other),
            formula=mine * theirs,
            domain=merged,
            steps=Pair._steps_of(self, other),
        )

    __rmul__ = __mul__

    def __floordiv__(self, other):
        if Pair._defers(other):
            return NotImplemented
        mine, theirs, merged = Pair._broadcast(self, other)
        return Pair(
            value=self.value // Pair._value_of(other),
            formula=sympy.floor(mine / theirs),
            domain=merged,
            steps=Pair._steps_of(self, other),
        )

    def __rfloordiv__(self, other):
        if Pair._defers(other):  # pragma: no cover
            # unreachable: object-array-of-Pairs dispatches element-wise
            return NotImplemented
        mine, theirs, merged = Pair._broadcast(self, other)
        return Pair(
            value=Pair._value_of(other) // self.value,
            formula=sympy.floor(theirs / mine),
            domain=merged,
            steps=Pair._steps_of(self, other),
        )

    def __divmod__(self, other):
        return (self // other, self % other)

    def __rdivmod__(self, other):
        return (other // self, other % self)

    # In-place dunders, third design (2026-08-22). The two setitem
    # routings of 2026-08-21 regressed predict paths and were
    # reverted. This one mutates BOTH lanes of self directly (no
    # Piecewise overwrite machinery) and notifies a view's parent only
    # when the view is a provably invertible axis permutation;
    # anything else refuses in one sentence.
    def _inplace(self, other, op):
        r = op(other)
        if r is NotImplemented or not isinstance(r, Pair):
            return NotImplemented
        prior = self.formula
        rv = Pair._value_of(r.value)
        if isinstance(self.value, np.ndarray):
            self.value[...] = rv
        else:
            self.value = r.value
        self.formula = r.formula
        self._axis_bounds = r._axis_bounds
        self._record_write(prior, r)
        link = getattr(self, "_alias_parent", None)
        if link is not None:
            parent, perm = link
            from .helpers import _AXIS_SYMBOLS

            back = {
                _AXIS_SYMBOLS[new]: _AXIS_SYMBOLS[old]
                for old, new in enumerate(perm)
                if new != old
            }
            pprior = parent.formula
            pv = np.asarray(rv)
            if pv.ndim > 1:
                # undo the forward permutation on the value lane
                inv = np.argsort(np.asarray(perm))
                pv = np.transpose(pv, axes=tuple(inv))
            if isinstance(parent.value, np.ndarray):
                parent.value[...] = pv
            else:
                parent.value = rv
            parent.formula = (
                r.formula.subs(back, simultaneous=True) if back else r.formula
            )
            parent._record_write(pprior, r)
        return self

    def __iadd__(self, other):
        return self._inplace(other, self.__add__)

    def __isub__(self, other):
        return self._inplace(other, self.__sub__)

    def __imul__(self, other):
        return self._inplace(other, self.__mul__)

    def __itruediv__(self, other):
        return self._inplace(other, self.__truediv__)

    def __round__(self, ndigits=None):
        # exact except at half-way ties, where Python rounds to even
        # and floor(x + 1/2) rounds up: the tie-free condition is
        # recorded as a path guard, same contract as median's ordering
        n = 0 if ndigits is None else int(ndigits)
        scale = sympy.Integer(10) ** n
        _GUARDS.append(
            sympy.Ne(sympy.Mod(self.formula * scale + sympy.Rational(1, 2), 1), 0)
        )
        formula = sympy.floor(self.formula * scale + sympy.Rational(1, 2)) / scale
        value = round(
            float(np.asarray(self.value).item()), ndigits if ndigits is not None else 0
        )
        if ndigits is None:
            value = int(value)
        return Pair(value, formula, None, steps=(self,))

    def __mod__(self, other):
        if Pair._defers(other):
            return NotImplemented
        mine, theirs, merged = Pair._broadcast(self, other)
        return Pair(
            value=self.value % Pair._value_of(other),
            formula=sympy.Mod(mine, theirs),
            domain=merged,
            steps=Pair._steps_of(self, other),
        )

    def __rmod__(self, other):
        if Pair._defers(other):  # pragma: no cover
            # unreachable: object-array-of-Pairs dispatches element-wise
            return NotImplemented
        mine, theirs, merged = Pair._broadcast(self, other)
        return Pair(
            value=Pair._value_of(other) % self.value,
            formula=sympy.Mod(theirs, mine),
            domain=merged,
            steps=Pair._steps_of(self, other),
        )

    def __matmul__(self, other):
        from .maps.numpy import _matmul

        return _matmul(self, other)

    def __rmatmul__(self, other):  # pragma: no cover
        # unreachable: plain @ Pair routes through the np.matmul ufunc
        # path, not this reflected dunder
        from .maps.numpy import _matmul

        return _matmul(other, self)

    def __abs__(self):
        return Pair(
            abs(self.value),
            sympy.Abs(self.formula),
            domain=self._axis_bounds,
            steps=(self,),
        )

    def __bool__(self):
        # Branch capture: a scalar condition (if x > 0:) is decided by the
        # concrete lane and RECORDED -- the branch taken becomes a hypothesis
        # on the certificate. to_sympy harvests _GUARDS into .preconditions.
        if Pair._is_condition(self.formula) and np.size(self.value) == 1:
            # scalar or size-1 array: unambiguous, same as numpy's own
            # bool() rules
            outcome = bool(np.asarray(self.value).ravel()[0])
            _GUARDS.append(self.formula if outcome else sympy.Not(self.formula))
            return outcome
        if np.size(self.value) == 1:
            # plain truthiness of a traced NUMBER (if flag:) IS a
            # comparison -- Python defines it as x != 0. Same branch
            # capture, guard spelled explicitly
            outcome = bool(np.asarray(self.value).ravel()[0])
            cond = sympy.Ne(self.formula, 0)
            _GUARDS.append(cond if outcome else sympy.Not(cond))
            return outcome
        # arrays: ambiguous, like numpy's own error -- use .all()/.any().
        raise NotImplementedError(
            "data-dependent branch on a traced value; "
            "for masks use .all()/.any(), for combining use & | ~"
        )

    def __array__(self, dtype=None, copy=None):
        """Coercion is deliberate decompression: an indexed Pair becomes an
        object array of per-element scalar Pairs, so the trace survives
        element by element. Forced numeric dtypes would discard formulas."""
        if dtype is not None and np.dtype(dtype) != object:
            raise NotImplementedError(
                f"coercion to dtype={dtype} would discard the formula"
            )
        if self._axis_bounds is None:
            out = np.empty((), dtype=object)
            out[()] = self
            return out
        shape = tuple(hi - lo for lo, hi in self._axis_bounds)
        n = int(np.prod(shape))
        if n > 4096:
            raise NotImplementedError(
                f"coercion would unroll {n} elements; the indexed form is lost"
            )
        out = np.empty(shape, dtype=object)
        for idx in np.ndindex(shape):
            out[idx] = self[idx if len(idx) > 1 else idx[0]]
        return out

    # bare-number conversions discard the formula: the trace silently dies
    # otherwise. Use .value for a deliberate exit.
    def __float__(self):
        raise NotImplementedError(
            "float() on a traced value discards the formula; use .value"
        )

    def __int__(self):
        raise NotImplementedError(
            "int() on a traced value discards the formula; use .value"
        )

    def __complex__(self):
        raise NotImplementedError(
            "complex() on a traced value discards the formula; use .value"
        )

    # facts about the concrete lane; some library bodies read these
    # before doing any math
    def isnan(self):
        # numpy's object-dtype loop convention: validation checks are
        # concrete facts about this trace, not mathematics (same
        # doctrine as the CONCRETE registry names)
        return np.isnan(np.asarray(Pair._value_of(self.value)))

    def isinf(self):
        return np.isinf(np.asarray(Pair._value_of(self.value)))

    def isfinite(self):
        return np.isfinite(np.asarray(Pair._value_of(self.value)))

    def fill(self, value):
        # ndarray.fill is a whole-array overwrite: both lanes at once
        self[...] = value

    def tolist(self):
        # decompression to scalar Pairs: each element keeps its formula
        out = self[...] if np.ndim(self.value) else self
        return [out[k] for k in range(len(np.asarray(self.value)))]

    definitions = {}  # folded-loop meanings; set per-result by to_sympy

    def expand_formula(self):
        """The certificate's formula with every folded definition
        inlined: the monolithic expression for machine consumers
        (lambdify, equivalence checking). Can be very large."""
        from .recurrence import inline

        if not self.definitions:
            return self.formula
        f = self.formula
        if isinstance(f, sympy.NDimArray):
            return sympy.ImmutableDenseNDimArray(
                [inline(e, self.definitions) for e in f], f.shape
            )
        if isinstance(f, sympy.Basic):
            return inline(f, self.definitions)
        return f

    def pretty(self):
        """The human view: formula and definitions with shared
        subexpressions cse-named, one small block per definition."""
        parts = []
        exprs = []
        labels = []
        # definition-before-use order: a definition referencing other
        # defined symbols prints after them
        defs = dict(self.definitions)
        ordered = []
        placed = set()
        while defs:
            progressed = False
            for sym in list(defs):
                deps = defs[sym].free_symbols & set(defs) - {sym}
                if deps <= placed:
                    ordered.append((sym, defs.pop(sym)))
                    placed.add(sym)
                    progressed = True
            if not progressed:  # cycle safety: dump remainder as-is
                ordered.extend(defs.items())
                break
        for sym, d in ordered:
            labels.append(str(sym))
            exprs.append(d)
        f = self.formula
        elements = (
            list(f) if isinstance(f, sympy.NDimArray) else [f]
        )
        for k, e in enumerate(elements):
            if isinstance(e, sympy.Basic):
                labels.append(f"formula[{k}]" if len(elements) > 1 else "formula")
                exprs.append(e)
        # preconditions one conjunct per line: an And is a LIST of
        # facts, and a list reads as lines; conjuncts join the cse
        # pass so they share t-names with the formula
        pre = getattr(self, "preconditions", None)
        if isinstance(pre, sympy.Basic) and pre is not sympy.true:
            conjuncts = (
                list(pre.args) if isinstance(pre, sympy.And) else [pre]
            )
            for k, c in enumerate(conjuncts):
                labels.append(f"assumes[{k}]")
                exprs.append(c)
        if not exprs:
            return str(f)
        subs, reduced = sympy.cse(
            exprs, symbols=sympy.numbered_symbols("t"), order="none"
        )
        import textwrap

        # header: what was verified, what is assumed -- the reader
        # sees the certificate's trust story before any mathematics
        for rec in getattr(self, "unchecked", ()) or ():
            try:
                name, checks = rec[0], rec[1]
                verdicts = ", ".join(f"{c}: {v}" for c, v in checks)
                parts.append(f"# {name} -- {verdicts}")
            except Exception:
                continue
        if parts:
            parts.append("")

        rows = [(str(sym), str(e)) for sym, e in subs]
        rows.append((None, None))  # section break
        rows.extend(
            (label, str(e)) for label, e in zip(labels, reduced)
        )
        width = max(
            (len(lbl) for lbl, _ in rows if lbl is not None), default=0
        )
        for label, rhs in rows:
            if label is None:
                parts.append("")
                continue
            lead = f"{label.ljust(width)} = "
            wrapped = textwrap.wrap(
                rhs,
                width=100,
                initial_indent=lead,
                subsequent_indent=" " * (width + 3),
                break_long_words=False,
                break_on_hyphens=False,
            )
            parts.extend(wrapped if wrapped else [lead])
        tex_rows = [(str(sym), e) for sym, e in subs] + list(
            zip(labels, reduced)
        )
        def tex_label(lbl):
            # KaTeX rejects raw specials inside \text{}
            for ch in "\\%$#&_{}":
                lbl = lbl.replace(ch, "\\" + ch)
            return lbl

        tex_lines = [
            rf"\text{{{tex_label(lbl)}}} &= {sympy.latex(e)} \\"
            for lbl, e in tex_rows
        ]
        # several small display blocks, not one giant aligned: math
        # renderers (GitHub's notebook view especially) fail silently
        # on oversized single blocks and dump the source as text
        blocks = []
        chunk = []
        size = 0
        for line in tex_lines:
            chunk.append(line)
            size += len(line)
            if size > 1500:
                blocks.append(chunk)
                chunk, size = [], 0
        if chunk:
            blocks.append(chunk)
        out = CertificateText("\n".join(parts))
        # sympy's own wrapper convention: GitHub's notebook renderer
        # accepts $\displaystyle ...$ (what every sympy cell emits)
        # where it rejects $$ blocks
        out._latex = "\n\n".join(
            r"$\displaystyle \begin{aligned}"
            + "".join(b)
            + r"\end{aligned}$"
            for b in blocks
        )
        return out

    def dot(self, other):
        return np.dot(self, other)

    def argsort(self, axis=-1, kind=None, order=None):
        # index positions are trace facts: same route as np.argsort
        return np.argsort(self, axis=axis)

    def argmax(self, axis=None):
        return np.argmax(self, axis=axis)

    def argmin(self, axis=None):
        return np.argmin(self, axis=axis)

    @property
    def base(self):
        # memory-ownership bookkeeping, not math: view checks read it
        return np.asarray(self.value).base

    @property
    def ndim(self):
        return np.ndim(self.value)

    @property
    def shape(self):
        return np.shape(self.value)

    @property
    def preconditions(self):
        """Branch conditions recorded during the trace this Pair came
        from (path-scoped: the formula holds for inputs satisfying
        them). Trace-global; to_sympy pins a snapshot on its result."""
        stored = self.__dict__.get("_preconditions")
        if stored is not None:
            return stored
        return sympy.And(*_GUARDS) if _GUARDS else sympy.true

    @preconditions.setter
    def preconditions(self, value):
        self.__dict__["_preconditions"] = value

    @property
    def unchecked(self):
        """Opaque-call records for the atoms appearing in THIS Pair's
        derivation: what the formula assumes rather than derives."""
        stored = self.__dict__.get("_unchecked")
        if stored is not None:
            return stored
        names = set()
        for formula in self.steps:
            for base in formula.atoms(sympy.IndexedBase):
                names.add(str(base.label))
            for fn in formula.atoms(sympy.Function):
                names.add(type(fn).__name__)
        records = []
        for entry in _OPAQUE:
            key = entry[-1][0].split("[")[0].rstrip("*").rstrip("_")
            if any(n == key or n.startswith(key + "_") for n in names):
                records.append(entry)
        return tuple(records)

    @unchecked.setter
    def unchecked(self, value):
        self.__dict__["_unchecked"] = value

    @property
    def size(self):
        return int(np.size(self.value))

    @property
    def flags(self):
        return np.asarray(self.value).flags

    def mean(self, axis=None, **kwargs):
        from .maps.numpy import _sum

        if self._axis_bounds is None:
            return self
        if axis is None:
            n = int(np.prod([hi - lo for lo, hi in self._axis_bounds]))
            return _sum(self) / n
        k = axis % len(self._axis_bounds)
        lo, hi = self._axis_bounds[k]
        return _sum(self, axis=k) / (hi - lo)

    def sum(self, axis=None, **kwargs):
        from .maps.numpy import _sum

        return _sum(self, axis=axis)

    def max(self, axis=None, **kwargs):
        return np.maximum.reduce(self, axis=axis, **kwargs)

    def min(self, axis=None, **kwargs):
        return np.minimum.reduce(self, axis=axis, **kwargs)

    @property
    def real(self):
        value = np.real(self.value)
        formula = self.formula if np.isrealobj(self.value) else sympy.re(self.formula)
        return Pair(value, formula, self._axis_bounds, steps=(self,))

    @property
    def imag(self):
        if np.isrealobj(self.value):
            return Pair(
                np.imag(self.value), sympy.Integer(0), self._axis_bounds, steps=(self,)
            )
        return Pair(
            np.imag(self.value), sympy.im(self.formula), self._axis_bounds, steps=(self,)
        )

    def conj(self):
        if np.isrealobj(self.value):
            return self
        return Pair(
            np.conj(self.value),
            sympy.conjugate(self.formula),
            self._axis_bounds,
            steps=(self,),
        )

    def setflags(self, **kwargs):
        pass  # writeability bookkeeping; the traced copy is ours

    def __index__(self):
        # a Pair used AS AN INDEX is bookkeeping (positions are trace
        # facts, like find_interval); non-integral values refuse
        v = self.value
        if np.ndim(v) == 0 and float(v) == int(v):
            return int(v)
        raise TypeError("only integral scalar Pairs can index")

    def copy(self, order="C"):
        value = self.value.copy() if hasattr(self.value, "copy") else self.value
        return Pair(value, self.formula, self._axis_bounds, steps=(self,))

    def var(self, axis=None, ddof=0, **kwargs):
        from .maps.numpy import _var

        return _var(self, axis=axis, ddof=ddof)

    def std(self, axis=None, ddof=0, **kwargs):
        from .maps.numpy import _std

        return _std(self, axis=axis, ddof=ddof)

    @property
    def flat(self):
        # numpy's flat supports WRITES (A.flat[::n+1] += alpha is the
        # add-to-diagonal idiom): reads come from the flattened copy,
        # writes translate elementwise onto the parent
        return _FlatWriter(self)

    def ravel(self, order="C"):
        # flattening is a layout-preserving reshape
        return self.reshape((int(np.size(self.value)),))

    def flatten(self, order="C"):
        return self.ravel()

    def squeeze(self, axis=None):
        # removing extent-1 axes is a layout-preserving reshape
        return self.reshape(np.squeeze(np.asarray(self.value), axis=axis).shape)

    def astype(self, dtype=None, copy=True, **kwargs):
        # float casts are math-neutral. Integer casts are LABEL
        # bookkeeping when the values are already integral; truncation
        # of non-integral values would change the math and refuses.
        vals = np.asarray(Pair._value_of(self.value))
        if dtype is not None and np.dtype(dtype).kind not in "fc":
            if np.dtype(dtype).kind in "iub" and np.all(vals == np.floor(vals)):
                # label cast: formula unchanged, but the VALUE LANE must
                # really convert -- downstream bool/bitwise code depends
                # on the actual dtype
                return Pair(
                    vals.astype(dtype), self.formula, self._axis_bounds, steps=(self,)
                )
            raise NotImplementedError("astype to non-float would change the math")
        value = vals.astype(dtype) if dtype is not None and vals.ndim else self.value
        return Pair(value, self.formula, self._axis_bounds, steps=(self,))

    @property
    def device(self):
        # array-API bookkeeping; the concrete lane lives wherever numpy is
        return getattr(np.asarray(self.value), "device", "cpu")

    @property
    def dtype(self):
        # the TRUTH: the concrete lane's numeric dtype. (An object duck
        # lived here once, for numpy's mean cast branch -- Pair.mean made
        # it obsolete, and the lie leaked into every finfo/kind gate.)
        value = np.asarray(self.value)
        if value.dtype == object:
            return np.dtype(float)
        return value.dtype

    def __truediv__(self, other):
        if Pair._defers(other):
            return NotImplemented  # self / other
        mine, theirs, merged = Pair._broadcast(self, other)
        return Pair(
            value=self.value / Pair._value_of(other),
            formula=mine / theirs,
            domain=merged,
            steps=Pair._steps_of(self, other),
        )

    def __rtruediv__(self, other):
        if Pair._defers(other):  # pragma: no cover
            # unreachable: object-array-of-Pairs dispatches element-wise
            return NotImplemented  # other / self
        mine, theirs, merged = Pair._broadcast(self, other)
        return Pair(
            value=Pair._value_of(other) / self.value,
            formula=theirs / mine,
            domain=merged,
            steps=Pair._steps_of(self, other),
        )

    def __pow__(self, other):
        if Pair._defers(other):
            return NotImplemented  # self ** other
        mine, theirs, merged = Pair._broadcast(self, other)
        return Pair(
            value=self.value ** Pair._value_of(other),
            formula=mine**theirs,
            domain=merged,
            steps=Pair._steps_of(self, other),
        )

    def __rpow__(self, other):
        if Pair._defers(other):  # pragma: no cover
            # unreachable: object-array-of-Pairs dispatches element-wise
            return NotImplemented  # other ** self
        mine, theirs, merged = Pair._broadcast(self, other)
        return Pair(
            value=Pair._value_of(other) ** self.value,
            formula=theirs**mine,
            domain=merged,
            steps=Pair._steps_of(self, other),
        )

    def __neg__(self):  # -self
        return Pair(
            -self.value, -self.formula, domain=self._axis_bounds, steps=(self,)
        )

    @classmethod
    def array(cls, name, value):
        # a private COPY: traced in-place arithmetic writes through
        # Pair.value, and the caller's buffer must never change
        value = np.array(value)
        if value.ndim > 5:
            raise NotImplementedError(
                "arrays beyond 5D are not supported.",
            )
        if value.ndim == 0:
            return cls(value[()], sympy.Symbol(name, real=True))
        idxs = tuple([axis_idx(idx) for idx in range(value.ndim)])
        formula = sympy.IndexedBase(name)[idxs]
        return cls(value, formula, domain=tuple((0, s) for s in value.shape))

    def __len__(self):
        n = self.value.shape[0]  # truth: the real array
        lo, hi = self._axis_bounds[0]
        assert n == hi - lo, "domain drifted from value"
        return n

    def __iter__(self):
        # explicit protocol: pandas' is_list_like (and any hasattr
        # check) must see an array, not a scalar. Elements keep their
        # formulas via the same indexing path as unpacking
        if self._axis_bounds is None:
            raise TypeError("scalar Pair is not iterable")
        return (self[k] for k in range(len(self)))

    def __getitem__(self, key):
        """Slicing and integer indexing; 1-D is just the N=1 case."""
        if isinstance(key, tuple) and key == ():
            return self  # numpy's 0-d unwrap idiom, vals[()]
        if self._axis_bounds is None:
            if key is Ellipsis or (
                np.ndim(self.value) == 1
                and np.size(self.value) == 1
                and key in (0, -1)
            ):
                # 0-d / size-1 unwrap idioms: x[...], x[0] on a
                # single-element result
                return self
            raise TypeError("scalar Pair is not subscriptable")
        if isinstance(key, Pair) and Pair._is_condition(key.formula):
            # mask gather u[u > 0]: the selection is data-dependent, but
            # its GUARDS are recorded lazily. If a reduction consumes
            # the gather (sum, bincount, mean -- the overwhelmingly
            # common case), it fuses the mask INTO the formula as a
            # Piecewise over the full range and no guards are needed;
            # any other use flushes the per-position guards at harvest,
            # keeping the certificate honest either way.
            mask = np.asarray(key.value, dtype=bool)
            sym = axis_idx(0)
            pending = []
            for pos in range(mask.size):
                cond = key.formula.subs(sym, pos)
                pending.append(cond if mask[pos] else sympy.Not(cond))
            idx = np.nonzero(mask)[0]
            if idx.size == 0:
                value = np.asarray(self.value)[mask]
                out = Pair(
                    value,
                    self.formula,
                    ((0, 0),) + tuple(self._axis_bounds[1:]),
                    steps=(self,),
                )
            else:
                out = self._axis_gather(0, idx, mask)
            out._mask_prov = (self, key)
            _session.pending_mask_guards[id(out)] = pending
            return out
        parts = key if isinstance(key, tuple) else (key,)
        if any(k is None for k in parts):
            # w[:, None]: newaxis only inserts extent-1 axes -- apply the
            # rest of the key, then reshape to numpy's resulting shape
            rest = tuple(k for k in parts if k is not None)
            base = self[rest] if rest else self
            return base.reshape(np.shape(self.value[key]))
        gathered = self._fancy_gather(key)
        if gathered is not None:
            return gathered
        return self._getitem_nd(key)

    def _fancy_gather(self, key):
        """Concrete integer-array indexing (diag_indices and friends):
        the positions are compile-time facts, so gather scalar Pairs per
        position and return the decompressed object array."""

        def is_index_array(k):
            return (
                isinstance(k, (list, np.ndarray)) and np.asarray(k).dtype.kind in "iu"
            )

        parts = key if isinstance(key, tuple) else (key,)
        if not any(is_index_array(k) for k in parts):
            return None
        if any(
            is_index_array(k) and np.asarray(k).ndim == 0 for k in parts
        ):  # 0-d index arrays are ints in disguise
            norm = tuple(
                int(np.asarray(k))
                if is_index_array(k) and np.asarray(k).ndim == 0
                else k
                for k in parts
            )
            return self[norm if len(norm) > 1 else norm[0]]

        def is_full(k):
            return isinstance(k, slice) and k == slice(None)

        if not all(is_index_array(k) for k in parts):
            if sum(is_index_array(k) for k in parts) == 1 and all(
                is_index_array(k) or is_full(k) for k in parts
            ):
                # X[:, cols]: gather along ONE axis, others untouched
                ax = next(
                    i for i, k in enumerate(parts) if is_index_array(k)
                )
                idx = np.asarray(parts[ax])
                if idx.ndim == 1 and 1 <= idx.size <= 4096:
                    return self._axis_gather(ax, idx, key)
            if all(
                is_index_array(k) or isinstance(k, (int, np.integer))
                for k in parts
            ):
                # X[order, 1]: ints broadcast against the index array
                # (numpy's own rule); positions stay concrete facts
                arrs = np.broadcast_arrays(
                    *[np.asarray(k) for k in parts]
                )
                out = np.empty(arrs[0].shape, dtype=object)
                for pos in np.ndindex(arrs[0].shape):
                    at = tuple(int(a[pos]) for a in arrs)
                    out[pos] = self[at]
                return out
            raise NotImplementedError("mixed fancy/slice indexing not supported")
        if len(parts) == 1:
            idx = np.asarray(parts[0])
            if idx.ndim == 1 and idx.size == 1:
                return self._axis_gather(0, idx, key)
            if idx.ndim == 1 and 2 <= idx.size <= 4096:
                strides = np.diff(idx)
                if len(set(strides.tolist())) != 1:
                    # irregular gather (pivot permutations, argsort):
                    # ONE rule through a recorded index table,
                    # u[[0, 1, 3]] -> u[gather_0[i]], table disclosed
                    name = f"gather_{len(_OPAQUE)}"
                    table = sympy.IndexedBase(name)
                    sym = axis_idx(0)
                    formula = self.formula.subs(sym, table[sym])
                    _OPAQUE.append(
                        (
                            name,
                            (("table", "concrete"),),
                            (str(table[sym]), f"{name} = {idx.tolist()}"),
                        )
                    )
                    value = self.value[idx]
                    return Pair(
                        value.copy() if isinstance(value, np.ndarray) else value,
                        formula,
                        ((0, int(idx.size)),) + tuple(self._axis_bounds[1:]),
                        steps=(self,),
                    )
                if True:
                    # affine gather: u[[3,2,1,0]] is the remap i -> 3 - i,
                    # same machinery as strided slices, ONE indexed formula
                    d, start = int(strides[0]), int(idx[0])
                    sym = axis_idx(0)
                    index_map = {sym: d * sym + start}
                    index_map.update(
                        {
                            axis_idx(ax): axis_idx(ax)
                            for ax in range(1, len(self._axis_bounds))
                        }
                    )
                    value = self.value[np.asarray(parts[0])]
                    return self._remap(
                        value=value.copy() if isinstance(value, np.ndarray) else value,
                        index_map=index_map,
                        axis_bounds=((0, int(idx.size)),)
                        + tuple(self._axis_bounds[1:]),
                    )
        arrays = np.broadcast_arrays(*[np.asarray(k) for k in parts])
        out = np.empty(arrays[0].shape, dtype=object)
        for pos in np.ndindex(arrays[0].shape):
            idx = tuple(int(a[pos]) for a in arrays)
            out[pos] = self[idx if len(idx) > 1 else idx[0]]
        return out

    def _axis_gather(self, ax, idx, key):
        """Gather along one axis: affine indices remap, irregular ones
        go through a recorded table."""
        sym = axis_idx(ax)
        strides = np.diff(idx) if idx.size >= 2 else np.array([1])
        value = self.value[key]
        if isinstance(value, np.ndarray):
            value = value.copy()
        bounds = (
            tuple(self._axis_bounds[:ax])
            + ((0, int(idx.size)),)
            + tuple(self._axis_bounds[ax + 1 :])
        )
        if len(set(strides.tolist())) == 1:
            d, start = int(strides[0]), int(idx[0])
            index_map = {sym: d * sym + start}
            index_map.update(
                {
                    axis_idx(a): axis_idx(a)
                    for a in range(len(self._axis_bounds))
                    if a != ax
                }
            )
            return self._remap(value, index_map, bounds)
        name = f"gather_{len(_OPAQUE)}"
        table = sympy.IndexedBase(name)
        formula = self.formula.subs(sym, table[sym])
        _OPAQUE.append(
            (
                name,
                (("table", "concrete"),),
                (str(table[sym]), f"{name} = {idx.tolist()}"),
            )
        )
        return Pair(value, formula, bounds, steps=(self,))

    def __array_ufunc__(self, ufunc, method, *inputs, out=None, **kwargs):
        if out is not None:
            # in-place into an OBJECT array is honest mutation: each
            # slot re-binds to a fresh traced scalar (the bag -=
            # pattern from in-place updates on decompressed values).
            # Numeric destinations would silently drop formulas.
            if (
                method == "__call__"
                and len(out) == 1
                and isinstance(out[0], np.ndarray)
                and out[0].dtype == object
            ):
                r = self.__array_ufunc__(ufunc, method, *inputs, **kwargs)
                if r is NotImplemented:
                    return r
                dst = out[0]
                if isinstance(r, Pair):
                    for idx in range(dst.size):
                        dst.ravel()[idx] = r[idx] if r.shape else r
                else:
                    for idx, e in enumerate(np.ravel(r)):
                        dst.ravel()[idx] = e
                return dst
            if (
                method == "__call__"
                and len(out) == 1
                and isinstance(out[0], Pair)
                and getattr(out[0], "_slice_of", None) is None
            ):
                # whole-Pair destinations only: our slice views hold
                # VALUE COPIES, so an in-place write would not reach
                # the parent and the parent's lanes would silently
                # diverge (chi2's accumulator taught this)
                # tanh(K, out=K): the destination is itself traced, so
                # both lanes rebind. The value lane writes IN PLACE so
                # external aliases of the buffer stay coherent.
                r = self.__array_ufunc__(ufunc, method, *inputs, **kwargs)
                if r is NotImplemented or not isinstance(r, Pair):
                    return r
                dst = out[0]
                if isinstance(dst.value, np.ndarray):
                    dst.value[...] = r.value
                else:
                    dst.value = r.value
                prior = dst.formula
                dst.formula = r.formula
                dst._axis_bounds = r._axis_bounds
                dst._record_write(prior, r)
                return dst
            dst_raw = out[0]
            if (
                isinstance(dst_raw, np.ndarray)
                and dst_raw.dtype != object
            ):
                # out= into a RAW buffer (X -= offset in library code):
                # Python rebinds the augmented-assignment name to our
                # return value, so the Pair takes over the name; the
                # buffer gets the VALUES (aliases stay numerically
                # coherent) and its formula origin is registered, so a
                # later atom receiving this buffer discloses it. An
                # alias used as an OPERAND later hits the raw-operand
                # refusal loudly; nothing diverges silently.
                import weakref

                sub_kwargs = {
                    k: v for k, v in kwargs.items() if k != "out"
                }
                r = self.__array_ufunc__(ufunc, method, *inputs, **sub_kwargs)
                if r is NotImplemented or not isinstance(r, Pair):
                    return r
                dst_raw[...] = np.asarray(
                    Pair._value_of(r.value), dtype=dst_raw.dtype
                )
                _session.value_origins[id(dst_raw)] = (
                    weakref.ref(dst_raw),
                    r.formula,
                )
                return r
            raise NotImplementedError("out= is not supported (mutation)")
        if method == "reduce" and ufunc in (np.maximum, np.minimum, np.add):
            a = inputs[0]
            axis = kwargs.get("axis", 0)
            full = axis is None or (
                isinstance(a, Pair)
                and a._axis_bounds is not None
                and len(a._axis_bounds) == 1
                and axis == 0
            )
            if isinstance(a, Pair) and a._axis_bounds is not None and full:
                if ufunc is np.add and len(a._axis_bounds) == 1:
                    from .maps.numpy import _sum

                    return _sum(a)
                extents = [hi - lo for lo, hi in a._axis_bounds]
                if ufunc is not np.add and int(np.prod(extents)) <= 4096:
                    letters = [
                        axis_idx(ax) for ax in range(len(a._axis_bounds))
                    ]
                    op = sympy.Max if ufunc is np.maximum else sympy.Min
                    elems = [
                        a.formula.subs(
                            dict(zip(letters, pos)), simultaneous=True
                        )
                        for pos in np.ndindex(*extents)
                    ]
                    formula = op(
                        *elems,
                        evaluate=False,  # canonical sorting of n large args is quadratic
                    )
                    return Pair(
                        ufunc.reduce(a.value, axis=None),
                        formula,
                        None,
                        steps=(a,),
                    )
            if (
                isinstance(a, Pair)
                and a._axis_bounds is not None
                and isinstance(axis, int)
                and ufunc is not np.add
            ):
                bounds = a._axis_bounds
                k_ax = axis % len(bounds)
                lo, hi = bounds[k_ax]
                if hi - lo <= 4096:
                    # per-axis Max/Min: bind one letter over its concrete
                    # range, survivors renumber down (the letter invariant)
                    rename = {
                        axis_idx(ax): axis_idx(ax - 1)
                        for ax in range(k_ax + 1, len(bounds))
                    }
                    op = sympy.Max if ufunc is np.maximum else sympy.Min
                    elems = [
                        a.formula.subs(
                            {axis_idx(k_ax): v, **rename}, simultaneous=True
                        )
                        for v in range(lo, hi)
                    ]
                    formula = op(*elems, evaluate=False)
                    new_bounds = bounds[:k_ax] + bounds[k_ax + 1 :]
                    return Pair(
                        ufunc.reduce(a.value, axis=k_ax),
                        formula,
                        new_bounds or None,
                        steps=(a,),
                    )
            if (
                isinstance(a, np.ndarray)
                and a.dtype == object
                and a.size <= 4096
                and all(isinstance(e, Pair) for e in a.ravel())
                and ufunc is not np.add
            ):
                op = sympy.Max if ufunc is np.maximum else sympy.Min
                formula = op(
                    *[e.formula for e in a.ravel()], evaluate=False
                )
                return Pair(
                    ufunc.reduce(Pair._value_of(a), axis=None),
                    formula,
                    None,
                    steps=tuple(a.ravel()),
                )
        if method != "__call__" or kwargs.get("out") is not None:
            raise NotImplementedError(f"{ufunc.__name__}.{method} not supported")

        if any(
            isinstance(x, np.ndarray)
            and x.dtype == object
            and any(isinstance(e, Pair) for e in x.ravel())
            for x in inputs
        ):
            # a decompressed operand: decompress the Pair side too and
            # let numpy's object loop run element by element through
            # the attached methods -- honest per-element formulas
            conv = [
                np.asarray(x) if isinstance(x, Pair) else x for x in inputs
            ]
            return ufunc(*conv, **kwargs)

        if ufunc is np.add:
            return Pair._binary(inputs, Pair.__add__, Pair.__radd__, self)
        if ufunc is np.subtract:
            return Pair._binary(inputs, Pair.__sub__, Pair.__rsub__, self)
        if ufunc is np.multiply:
            return Pair._binary(inputs, Pair.__mul__, Pair.__rmul__, self)
        if ufunc is np.true_divide:
            return Pair._binary(inputs, Pair.__truediv__, Pair.__rtruediv__, self)
        if ufunc is np.power:
            return Pair._binary(inputs, Pair.__pow__, Pair.__rpow__, self)
        if ufunc is np.negative:
            return -inputs[0]
        if ufunc is np.matmul:
            from .maps.numpy import _matmul

            return _matmul(*inputs)

        target = UFUNC_TABLE.get(ufunc)
        if target is None:
            if ufunc.nout != 1:
                # two-output ufuncs with direct sympy forms compose
                # from single-output pieces
                if ufunc is np.modf and not kwargs:
                    from .maps.numpy import _modf

                    return _modf(*inputs)
                if ufunc is np.divmod and not kwargs:
                    from .maps.numpy import _divmod_entry

                    return _divmod_entry(*inputs)
                if ufunc is np.frexp and not kwargs:
                    from .maps.numpy import _frexp

                    return _frexp(*inputs)
                raise NotImplementedError(  # pragma: no cover
                    # unreachable: numpy exposes no nout>1 ufunc other
                    # than modf/divmod/frexp handled above
                    f"ufunc {ufunc.__name__} has {ufunc.nout} outputs"
                )
            return Pair._opaque_call(ufunc, inputs, kwargs)

        values = [Pair._numeric(Pair._value_of(x), copy=False) for x in inputs]
        domain = Pair._merge_domains(*(Pair._domain_of(x) for x in inputs))
        formulas = [
            Pair._shift_axes(
                Pair._formula_of(x),
                Pair._domain_of(x),
                0 if domain is None else len(domain),
            )
            for x in inputs
        ]

        from .helpers import tree_nodes_capped

        if any(
            isinstance(f, sympy.Basic)
            and tree_nodes_capped(f, 8192) is None
            for f in formulas
        ):
            # giant operands (unfoldable loop bodies) are destined to
            # fold into probes or hit the growth wall; paying sympy's
            # constructor simplification on them (Abs.eval -> signsimp
            # -> fraction is superlinear) buys nothing. Unevaluated is
            # the same mathematics.
            with sympy.evaluate(False):
                built = target(*formulas)
        else:
            built = target(*formulas)
        return Pair(
            ufunc(*values),
            built,
            domain,
            steps=Pair._steps_of(*inputs),
        )

    @staticmethod
    def _opaque_call(func, args, kwargs):
        """Seal a compiled call into a named atom; delegates to skverify.atoms."""
        from .atoms import opaque_call

        return opaque_call(func, args, kwargs)

    def __array_function__(self, func, types, args, kwargs):
        fn = FUNCTION_TABLE.get(func)
        if fn is not None:
            return fn(*args, **kwargs)  # curated: indexed formulas
        from .contracts import CONTRACTS

        if func.__name__ in CONTRACTS:
            return Pair._opaque_call(func, args, kwargs)
        inner = getattr(func, "__wrapped__", None)
        if inner is not None:
            # pure-Python numpy: run its real body on the Pairs; slices and
            # arithmetic inside dispatch back here, formulas unrolled per
            # element. A body that walls (finfo on the object dtype, type
            # gates) retries as an instrumented twin carrying the rewrites
            try:
                return inner(*args, **kwargs)
            except (TypeError, ValueError, AttributeError, NotImplementedError):
                from .instrument import runtime_twin

                twin = runtime_twin(inner)
                if twin is inner:
                    raise
                return twin(*args, **kwargs)
        return Pair._opaque_call(func, args, kwargs)


# relational & mask layer
# u > 0        -> Pair([True,...], u[i] > 0)     one rule, letters/domains reused
# (a) & (b)    -> And(a, b)                       raw Booleans, no bridge
# (u > 0).sum()-> Sum(Piecewise((1, cond), (0, True)))   via the bridge

_RELATIONALS = {
    "__lt__": (np.less, sympy.Lt),
    "__le__": (np.less_equal, sympy.Le),
    "__gt__": (np.greater, sympy.Gt),
    "__ge__": (np.greater_equal, sympy.Ge),
    "__eq__": (np.equal, sympy.Eq),
    "__ne__": (np.not_equal, sympy.Ne),
}

_MASK_OPS = {
    "__and__": (np.bitwise_and, sympy.And),
    "__or__": (np.bitwise_or, sympy.Or),
    "__xor__": (np.bitwise_xor, sympy.Xor),
}


def _piecewise_under_sum(expr):
    return isinstance(expr, sympy.Basic) and any(
        s.function.has(sympy.Piecewise) for s in expr.atoms(sympy.Sum)
    )


def _make_binary(np_op, sy_op, bridge):
    def op(self, other):
        if bridge and np.isscalar(other) and isinstance(other, float) and np.isnan(other):
            # comparing against NaN is finiteness VALIDATION, not
            # mathematics (sympy rightly refuses x < nan). The check
            # runs on concrete values; downstream code gets its plain
            # boolean answer.
            return np_op(self.value, other)
        mine, theirs, merged = Pair._broadcast(self, other, bridge=bridge)
        # sympy's relational constructor hoists Piecewise conditions OUT
        # of a Sum, leaking the bound index. Build unevaluated when that
        # hazard is present; the formula is the honest raw relation.
        hazard = _piecewise_under_sum(mine) or _piecewise_under_sum(theirs)
        # NaN inside an operand (zero-scale placeholders) makes the
        # ctor's piecewise_fold rebuild a relational against nan
        hazard = hazard or mine.has(sympy.nan) or theirs.has(sympy.nan)
        if not bridge:
            # mask combinators (& | ^): a NUMERIC operand (a 0/1 label
            # array through astype) is a mask spelled as numbers; the
            # inverse bridge Ne(f, 0) makes it the condition sympy's
            # And/Or require
            if not Pair._is_condition(mine):
                mine = sympy.Ne(mine, 0)
            if not Pair._is_condition(theirs):
                theirs = sympy.Ne(theirs, 0)
        if bridge and hazard:
            formula = sy_op(mine, theirs, evaluate=False)
        else:
            formula = sy_op(mine, theirs)
        return Pair(
            np_op(self.value, Pair._value_of(other)),
            formula,
            domain=merged,
            steps=Pair._steps_of(self, other),
        )

    return op


for _name, (_np_op, _sy_op) in _RELATIONALS.items():
    setattr(Pair, _name, _make_binary(_np_op, _sy_op, bridge=True))
for _name, (_np_op, _sy_op) in _MASK_OPS.items():
    setattr(Pair, _name, _make_binary(_np_op, _sy_op, bridge=False))
    setattr(Pair, "__r" + _name[2:], _make_binary(_np_op, _sy_op, bridge=False))


def _invert(self):
    return Pair(
        np.bitwise_not(self.value),
        sympy.Not(self.formula),
        domain=self._axis_bounds,
        steps=(self,),
    )


Pair.__invert__ = _invert
Pair.all = lambda self, axis=None: np.all(self, axis=axis)
Pair.any = lambda self, axis=None: np.any(self, axis=axis)
def _pair_hash(self):
    """Bucket by concrete value so dicts and sets of traced scalars
    work (label -> index maps). The identity decision is disclosed
    once per trace via the session's hashed-values record, not as
    per-comparison guards -- one readable line instead of n^2.
    Array Pairs stay unhashable, like ndarrays."""
    if isinstance(self.value, np.ndarray) and self.value.ndim:
        raise TypeError("unhashable: array Pair (like ndarray)")
    v = self.value.item() if hasattr(self.value, "item") else self.value
    key = (str(self.formula), float(v))
    _session.hashed.add(key)
    return hash(v)


Pair.__hash__ = _pair_hash  # elementwise __eq__ (numpy semantics): unhashable, like ndarray
