"""Poisson DG benchmarks: block assembly kernels, mat-vec kernels and linear solvers.

All of them use the same problem.

Correctness reference: ``Poisson.assemble()`` (``problem.stiff_mat`` and ``problem.mass_mat``).
Global dof numbering: ``element * Np + local_node``.
"""

import time

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse
import scipy.sparse.linalg
from jax.experimental import sparse as jsparse

from pyndg.mg.cg import pcg
from pyndg.mesh import Mesh
from pyndg.mesh.bc import BC
from pyndg.mesh.generate import generate_box_mesh
from pyndg.ops.meshops import MeshOps
from pyndg.physics.poisson import (
    Poisson,
    block_assemble_kernel,
    block_assemble_kernel_v2,
    block_assemble_kernel_v3,
    block_assemble_kernel_v4,
    make_matfree,
    matvec_cells,
    matvec_free,
    matvec_rows,
    matvec_segment,
    matvec_vmap,
    to_cell_blocks,
    to_row_blocks,
)

# Optional solver imports
try:
    import cupy as cp
    import cupyx.scipy.sparse as cp_sparse
    import cupyx.scipy.sparse.linalg as cp_spla
except ImportError:
    cp = cp_sparse = cp_spla = None

try:
    import nvmath
except ImportError:
    nvmath = None

try:
    from sksparse.cholmod import cholesky as cholmod_cholesky
except ImportError:
    cholmod_cholesky = None

try:
    import jax_amg
except ImportError:
    jax_amg = None

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

FREQ = 4.0
PARAMS = {"penalty": 20.0, "bc_tags": {1: BC.Dirichlet}}

# Problem shared by all benchmarks
MESH_SIZE = 6
DEGREE = 3

# Solver benchmark
SOLVERS = [
    "scipy",
    "cholmod",
    "cudss",
    "cusparse_cg",
    # "jax_amg",  # ON HOLD, need to compile stuff
    "cg",
    "my_cg",
    # JAX sparse-format and preconditioner tests.
    "jax_cg_bcsr",
    "jax_cg_jacobi",
    "jax_cg_block_jacobi",
    # JAX CG using the existing DG matvec kernels.
    "jax_cg_vmap",
    "jax_cg_segment",
    "jax_cg_cells",
    "jax_cg_rows",
    "jax_cg_free",
    # DG matvecs with element-block Jacobi preconditioning.
    "jax_cg_vmap_block_jacobi",
    "jax_cg_rows_block_jacobi",
    "jax_cg_free_block_jacobi",

    "cudss_v0_clean",
    "cudss_v1_spd",
    "cudss_v2_tril",
    "cudss_v3_amd",
    "cudss_v4_hybrid_exec",
    "cudss_v5_refine",
    "cudss_v6_cached",
    "cudss_v7_mixed",
    "cg_v1_jacobi",
    "cg_v2_chebyshev",
    "cg_v3_few_syncs",
    "cg_v4_warm_start",
]

# Kernel benchmark
ASSEMBLY_REPS = 3
MATVEC_REPS = 50
DROP_TOLS = (None, 1e-12)  # use about 1e-6 in float32

# A check passes if the relative max-norm error is below TOL_FACTOR * machine eps
TOL_FACTOR = 1e4
# Relative algebraic residual acceptance criterion.
SOLVER_RESIDUAL_TOL = 1e-4

SOLVER_MAX_TIME = 5.0

# Output layout
NAME_WIDTH = 38
COL_WIDTH = 12


# ---------------------------------------------------------------------------
# Manufactured solution
# ---------------------------------------------------------------------------

@jax.jit
def sol_fn(xyz):
    return jnp.prod(jnp.sin(FREQ * jnp.pi * xyz), axis=0)

@jax.jit
def rhs_fn(xyz):
    return xyz.shape[0] * FREQ * FREQ * jnp.pi * jnp.pi * sol_fn(xyz)

@jax.jit
def bc_fn(xyz, nxyz, maps):
    bc_eval = jnp.zeros(xyz.shape[1:])
    for bc in maps.values():
        vals = sol_fn(xyz.reshape(xyz.shape[0], -1)[:, bc])
        bc_eval = bc_eval.ravel().at[bc].set(vals).reshape(bc_eval.shape)
    return bc_eval


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def make_mesh(n):
    return Mesh(*generate_box_mesh(1.0, 1.0, 1.0, n))


def section(title):
    print(f"\n=== {title} ===")


def info(label, value):
    print(f"  {label:<{NAME_WIDTH}}{value}", flush=True)


def row(name, *cells):
    """One table row: left-aligned name, right-aligned columns."""
    body = "".join(f"{cell:>{COL_WIDTH}}" for cell in cells)
    print(f"  {name:<{NAME_WIDTH}}{body}", flush=True)


def header(title, *columns):
    print(f"\n--- {title} ---")
    row("name", *columns)
    print("  " + "-" * (NAME_WIDTH + COL_WIDTH * len(columns)))


def ms(seconds):
    return "-" if seconds is None else f"{1e3 * seconds:.3f}"


def sci(value):
    return "-" if value is None else f"{value:.2e}"


def timed(label, fn):
    t0 = time.perf_counter()
    out = fn()
    info(label, f"{ms(time.perf_counter() - t0):>{COL_WIDTH}} ms")
    return out


def bench(fn, *args, reps=10):
    """Time fn(*args). Returns (first, median, mean): first may include compilation."""
    times = []
    for _ in range(reps + 1):
        t0 = time.perf_counter()
        jax.block_until_ready(fn(*args))
        times.append(time.perf_counter() - t0)
    return times[0], np.median(times[1:]), np.mean(times[1:])


def compare(value, reference):
    """Relative max-norm error of dense arrays or sparse matrices; None if shapes differ."""
    if not scipy.sparse.issparse(reference):
        value, reference = np.asarray(value), np.asarray(reference)
        # Mat-vecs may return (K, Np) instead of a flat vector
        if value.size == reference.size and reference.ndim == 1:
            value = value.reshape(-1)
    if value.shape != reference.shape:
        return None
    return abs(value - reference).max() / abs(reference).max()


def passes(err, dtype):
    return err is not None and bool(err <= TOL_FACTOR * np.finfo(dtype).eps)


def status(ok):
    return "OK" if ok else "FAIL"


def print_matrix_diagnostics(A):
    A_csr = A.tocsr()
    csr_mb = (A_csr.data.nbytes + A_csr.indices.nbytes + A_csr.indptr.nbytes) / 1e6
    info("Matrix shape", A_csr.shape)
    info("Matrix nnz", A_csr.nnz)
    info("Matrix dtype (values / indices)", f"{A_csr.dtype} / {A_csr.indices.dtype}")
    info("Matrix CSR size", f"{csr_mb:.2f} MB")


# ---------------------------------------------------------------------------
# Sparse conversions of the (ij, blocks) format
# ---------------------------------------------------------------------------


def block_coo(ij, blocks):
    """Expand dense blocks into (rows, cols, data, n_block_entries) triplets."""
    ij = np.asarray(ij)
    data = np.asarray(blocks)
    nb, Np, _ = data.shape
    local = np.arange(Np)

    rows = np.broadcast_to(
        ij[:, 0, None, None] * Np + local[None, :, None], (nb, Np, Np)
    ).ravel()
    cols = np.broadcast_to(
        ij[:, 1, None, None] * Np + local[None, None, :], (nb, Np, Np)
    ).ravel()
    return rows, cols, data.ravel()


def to_scipy(ij, blocks, K):
    rows, cols, data = block_coo(ij, blocks)
    n = K * blocks.shape[1]
    return scipy.sparse.csr_matrix((data, (rows, cols)), shape=(n, n))


def to_jsparse(ij, blocks, K, drop_tol=None):
    """Host-side, run once. Returns (BCOO, BCSR)."""
    rows, cols, data = block_coo(ij, blocks)
    n = K * blocks.shape[1]

    if drop_tol is not None:  # remove (numerically) zero entries
        keep = np.abs(data) > drop_tol * np.abs(data).max()
        rows, cols, data = rows[keep], cols[keep], data[keep]

    order = np.lexsort((cols, rows))  # by row, then column
    rows, cols, data = rows[order], cols[order], data[order]

    values = jnp.asarray(data)
    indices = jnp.asarray(np.stack([rows, cols], axis=1), dtype=jnp.int32)
    bcoo = jsparse.BCOO((values, indices), shape=(n, n), indices_sorted=True)

    indptr = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=n))])
    bcsr = jsparse.BCSR(
        (values, jnp.asarray(cols, jnp.int32), jnp.asarray(indptr, jnp.int32)),
        shape=(n, n),
    )
    return bcoo, bcsr


@jax.jit
def matvec_bcoo(x, A):
    return A @ x


@jax.jit
def matvec_bcsr(x, A):
    return A @ x


# ---------------------------------------------------------------------------
# Linear solvers. Each returns (x, timings), or (None, reason) if unavailable.
# ---------------------------------------------------------------------------


def _solve_scipy(A, b, context=None):
    t0 = time.perf_counter()
    x = scipy.sparse.linalg.spsolve(A, b, use_umfpack=True)
    return x, {"solve": time.perf_counter() - t0}


def _solve_cholmod(A, b, context=None):
    if cholmod_cholesky is None:
        return None, "scikit-sparse is not installed"

    t0 = time.perf_counter()
    A_csc = A.tocsc()
    t_conv = time.perf_counter() - t0

    t0 = time.perf_counter()
    try:
        from sksparse.cholmod import CholeskyFactor

        cf = CholeskyFactor(A_csc)
        cf.factorize(A_csc)
        x = cf.solve(b)
    except (ImportError, AttributeError):
        res = cholmod_cholesky(A_csc)
        factor = res[0] if isinstance(res, tuple) else res
        if callable(factor):
            x = factor(b)
        elif hasattr(factor, "solve"):
            x = factor.solve(b)
        else:
            from sksparse.cholmod import cho_solve

            x = cho_solve((factor, None), b)
    t_solve = time.perf_counter() - t0

    return np.asarray(x).reshape(-1), {"prep": t_conv, "solve": t_solve}


def _cudss_dtype_code(np_dtype, cudss_mod):
    """Resolve CUDA data-type enum int for nvmath.bindings.cudss."""
    np_dtype = np.dtype(np_dtype)
    enum_cls = getattr(nvmath, "CudaDataType", None) if nvmath is not None else None
    if enum_cls is None:
        enum_cls = getattr(cudss_mod, "cudaDataType", None)

    name_map = {
        np.dtype(np.int32): "CUDA_R_32I",
        np.dtype(np.int64): "CUDA_R_64I",
        np.dtype(np.float32): "CUDA_R_32F",
        np.dtype(np.float64): "CUDA_R_64F",
    }
    if np_dtype not in name_map:
        raise ValueError(f"Unsupported dtype for cuDSS: {np_dtype}")

    enum_name = name_map[np_dtype]
    if enum_cls is not None and hasattr(enum_cls, enum_name):
        return int(getattr(enum_cls, enum_name))

    # Fallback for environments exposing cudaDataType via cuda.bindings
    for mod_path in ("cuda.bindings.cudart", "cuda.bindings.driver"):
        try:
            mod = __import__(mod_path, fromlist=["cudaDataType"])
            cdt = getattr(mod, "cudaDataType", None)
            if cdt is not None and hasattr(cdt, enum_name):
                return int(getattr(cdt, enum_name))
        except ImportError:
            pass

    raise RuntimeError(f"Could not resolve {enum_name} for nvmath.bindings.cudss")


def _solve_cudss(A, b, context=None):
    if cp is None or nvmath is None:
        return None, "CuPy and/or nvmath-python not installed"
    try:
        from nvmath.bindings import cudss
    except ImportError:
        return None, "nvmath.bindings.cudss unavailable"

    t0 = time.perf_counter()
    A_csr = A.tocsr()
    if A_csr.indices.dtype != np.int32 or A_csr.indptr.dtype != np.int32:
        A_csr.indices = A_csr.indices.astype(np.int32)
        A_csr.indptr = A_csr.indptr.astype(np.int32)
    A_gpu = cp_sparse.csr_matrix(A_csr)
    b_gpu = cp.asarray(b, dtype=A_csr.dtype)
    x_gpu = cp.zeros_like(b_gpu)
    cp.cuda.Stream.null.synchronize()

    n = int(A_gpu.shape[0])
    offset_type = _cudss_dtype_code(A_gpu.indptr.dtype, cudss)
    index_type = _cudss_dtype_code(A_gpu.indices.dtype, cudss)
    value_type = _cudss_dtype_code(A_gpu.dtype, cudss)

    handle = cudss.create()
    config = cudss.config_create()
    data = cudss.data_create(handle)

    # Signature: (nrows, ncols, nnz, row_start, row_end, col_indices,
    # values, offset_type, index_type, value_type, mtype, mview, index_base)
    mat_a = cudss.matrix_create_csr(
        n,
        n,
        int(A_gpu.nnz),
        int(A_gpu.indptr.data.ptr),
        0,  # row_end
        int(A_gpu.indices.data.ptr),
        int(A_gpu.data.data.ptr),
        offset_type,
        index_type,
        value_type,
        int(cudss.MatrixType.GENERAL),
        int(cudss.MatrixViewType.FULL),
        int(cudss.IndexBase.ZERO),
    )
    mat_b = cudss.matrix_create_dn(
        n, 1, n, int(b_gpu.data.ptr), value_type, int(cudss.Layout.COL_MAJOR)
    )
    mat_x = cudss.matrix_create_dn(
        n, 1, n, int(x_gpu.data.ptr), value_type, int(cudss.Layout.COL_MAJOR)
    )

    cudss.execute(handle, cudss.Phase.ANALYSIS, config, data, mat_a, mat_x, mat_b)
    cudss.execute(handle, cudss.Phase.FACTORIZATION, config, data, mat_a, mat_x, mat_b)

    t_h2d = time.perf_counter() - t0

    t0 = time.perf_counter()
    cudss.execute(handle, cudss.Phase.SOLVE, config, data, mat_a, mat_x, mat_b)
    cp.cuda.Stream.null.synchronize()
    t_solve = time.perf_counter() - t0

    cudss.matrix_destroy(mat_x)
    cudss.matrix_destroy(mat_b)
    cudss.matrix_destroy(mat_a)
    cudss.data_destroy(handle, data)
    cudss.config_destroy(config)
    cudss.destroy(handle)

    t0 = time.perf_counter()
    x = cp.asnumpy(x_gpu).reshape(-1)
    t_d2h = time.perf_counter() - t0

    return x, {"prep": t_h2d, "solve": t_solve, "fetch": t_d2h}


def _solve_cusparse_cg(A, b, context=None):
    if cp is None:
        return None, "CuPy is not installed"

    t0 = time.perf_counter()
    A_csr = A.tocsr()
    A_gpu = cp_sparse.csr_matrix(A_csr)
    b_gpu = cp.asarray(b, dtype=A_csr.dtype)
    cp.cuda.Stream.null.synchronize()
    t_h2d = time.perf_counter() - t0

    t0 = time.perf_counter()
    x_gpu, cg_info = cp_spla.cg(A_gpu, b_gpu, rtol=1e-7, maxiter=1000)
    cp.cuda.Stream.null.synchronize()
    t_solve = time.perf_counter() - t0

    t0 = time.perf_counter()
    x = cp.asnumpy(x_gpu)
    t_d2h = time.perf_counter() - t0

    timings = {"prep": t_h2d, "solve": t_solve, "fetch": t_d2h}
    return x, {**timings, "note": f"cg info={cg_info}"}


def _solve_jax(A, b, solve):
    """Shared transfer and timing logic for the JAX-based solvers."""
    t0 = time.perf_counter()
    A_jax = jsparse.BCOO.from_scipy_sparse(A)
    b_jax = jnp.asarray(b)
    A_jax.block_until_ready()
    b_jax.block_until_ready()
    t_h2d = time.perf_counter() - t0

    t0 = time.perf_counter()
    x_jax = solve(A_jax, b_jax)
    x_jax.block_until_ready()
    t_solve = time.perf_counter() - t0

    t0 = time.perf_counter()
    x = np.asarray(x_jax)
    t_d2h = time.perf_counter() - t0

    return x, {"prep": t_h2d, "solve": t_solve, "fetch": t_d2h}


def _solve_jax_amg(A, b, context=None):
    if jax_amg is None:
        return None, "jax_amg is not installed"
    return _solve_jax(A, b, jax_amg.solve)


def _solve_cg(A, b, context=None):
    def solve(A_jax, b_jax):
        return jax.scipy.sparse.linalg.cg(lambda v: A_jax @ v, b_jax, tol=1e-7)[0]

    return _solve_jax(A, b, solve)


def _solve_my_cg(A, b, context=None):
    def solve(A_jax, b_jax):
        return pcg(lambda v: A_jax @ v, b_jax, tol=1e-7).x

    return _solve_jax(A, b, solve)


def _block_until_ready_tree(tree):
    """Synchronize every JAX array in a pytree before stopping a timer."""
    for leaf in jax.tree_util.tree_leaves(tree):
        block = getattr(leaf, "block_until_ready", None)
        if block is not None:
            block()


def _solve_jax_operator(b, build_operator):
    """Solve with a JAX matvec builder and optional preconditioner.

    build_operator() returns (matvec, preconditioner, arrays_to_synchronize).
    """
    t0 = time.perf_counter()
    b_jax = jnp.asarray(b)
    matvec, preconditioner, ready = build_operator()
    _block_until_ready_tree((b_jax, ready))
    t_prep = time.perf_counter() - t0

    t0 = time.perf_counter()
    x_jax, cg_info = jax.scipy.sparse.linalg.cg(
        matvec,
        b_jax,
        tol=1e-7,
        M=preconditioner,
    )
    x_jax.block_until_ready()
    t_solve = time.perf_counter() - t0

    t0 = time.perf_counter()
    x = np.asarray(x_jax).reshape(-1)
    t_fetch = time.perf_counter() - t0

    timings = {"prep": t_prep, "solve": t_solve, "fetch": t_fetch}
    # JAX currently commonly returns info=None for CG. Preserve it when a
    # backend/version supplies a convergence code.
    if cg_info is not None:
        timings["note"] = f"cg info={cg_info}"
    return x, timings


def _solve_jax_bcsr(A, b, context=None):
    """JAX CG with BCSR storage built from the actual SciPy CSR matrix."""
    def build_operator():
        A_csr = A.tocsr(copy=True)
        A_csr.sum_duplicates()
        A_csr.sort_indices()
        A_jax = jsparse.BCSR(
            (
                jnp.asarray(A_csr.data),
                jnp.asarray(A_csr.indices, dtype=jnp.int32),
                jnp.asarray(A_csr.indptr, dtype=jnp.int32),
            ),
            shape=A_csr.shape,
        )
        return lambda v: A_jax @ v, None, A_jax

    return _solve_jax_operator(b, build_operator)


def _solve_jax_jacobi(A, b, context=None):
    """JAX BCOO-CG with scalar diagonal (Jacobi) preconditioning."""
    diagonal_np = np.asarray(A.diagonal())
    if not np.all(np.isfinite(diagonal_np)) or np.any(diagonal_np == 0):
        return None, "Jacobi preconditioner has a zero or non-finite diagonal"

    def build_operator():
        A_jax = jsparse.BCOO.from_scipy_sparse(A)
        diagonal = jnp.asarray(diagonal_np)

        def precondition(r):
            return r / diagonal

        return lambda v: A_jax @ v, precondition, (A_jax, diagonal)

    return _solve_jax_operator(b, build_operator)


def _get_solver_context(context):
    if context is None:
        return None, "DG solver context was not supplied"
    required = ("mesh_data", "dims", "ij", "blocks")
    missing = [key for key in required if key not in context]
    if missing:
        return None, f"DG solver context is missing: {', '.join(missing)}"
    return context, None


def _solve_jax_block_jacobi(A, b, context=None):
    """JAX BCOO-CG with an element-local dense block-Jacobi preconditioner."""
    context, error = _get_solver_context(context)
    if error is not None:
        return None, error

    def build_operator():
        A_jax = jsparse.BCOO.from_scipy_sparse(A)
        diag_blocks, _ = to_cell_blocks(context["mesh_data"], context["blocks"])
        K = int(context["dims"].K)
        Np = int(context["dims"].Np)
        inverse_blocks = jnp.linalg.inv(diag_blocks)

        def precondition(r):
            r_cells = r.reshape((K, Np))
            z_cells = jnp.einsum("kij,kj->ki", inverse_blocks, r_cells)
            return z_cells.reshape((-1,))

        return (
            lambda v: A_jax @ v,
            precondition,
            (A_jax, diag_blocks, inverse_blocks),
        )

    return _solve_jax_operator(b, build_operator)


def _solve_jax_dg_matvec(A, b, context, kernel, block_jacobi=False):
    """Run JAX CG with a DG matvec kernel and optional element-block Jacobi."""
    context, error = _get_solver_context(context)
    if error is not None:
        return None, error

    def build_operator():
        mesh_data = context["mesh_data"]
        dims = context["dims"]
        ij = jnp.asarray(context["ij"], dtype=jnp.int32)
        blocks = context["blocks"]

        if kernel == "vmap":
            matvec = lambda v: matvec_vmap(v, ij, blocks, dims.Np)
            ready = (ij, blocks)
        elif kernel == "segment":
            matvec = lambda v: matvec_segment(v, ij, blocks, dims.Np)
            ready = (ij, blocks)
        elif kernel in ("cells", "rows"):
            diag, neigh = to_cell_blocks(mesh_data, blocks)
            if kernel == "cells":
                e2e = jnp.asarray(mesh_data.e2e, dtype=jnp.int32)
                matvec = lambda v: matvec_cells(v, diag, neigh, e2e)
                ready = (diag, neigh, e2e)
            else:
                rows = to_row_blocks(diag, neigh)
                e2e = jnp.asarray(mesh_data.e2e, dtype=jnp.int32)
                cols = jnp.concatenate(
                    (
                        jnp.arange(dims.K, dtype=jnp.int32)[:, None],
                        e2e,
                    ),
                    axis=1,
                )
                matvec = lambda v: matvec_rows(v, rows, cols)
                ready = (rows, cols)
        elif kernel == "free":
            table = make_matfree(
                mesh_data,
                context.get("penalty", PARAMS["penalty"]),
                dims,
            )
            matvec = lambda v: matvec_free(v, table)
            ready = table
        else:
            raise ValueError(f"Unknown DG matvec kernel: {kernel}")

        preconditioner = None
        if block_jacobi:
            # Use the same element diagonal blocks for all three operator
            # representations. This isolates the matvec representation while
            # keeping the preconditioner mathematically identical.
            diag_blocks, _ = to_cell_blocks(mesh_data, blocks)
            inverse_blocks = jnp.linalg.inv(diag_blocks)

            def precondition(r):
                r_cells = r.reshape((int(dims.K), int(dims.Np)))
                z_cells = jnp.einsum("kij,kj->ki", inverse_blocks, r_cells)
                return z_cells.reshape((-1,))

            preconditioner = precondition
            ready = (ready, diag_blocks, inverse_blocks)

        return matvec, preconditioner, ready

    return _solve_jax_operator(b, build_operator)


def _solve_jax_vmap(A, b, context=None):
    return _solve_jax_dg_matvec(A, b, context, "vmap")


def _solve_jax_segment(A, b, context=None):
    return _solve_jax_dg_matvec(A, b, context, "segment")


def _solve_jax_cells(A, b, context=None):
    return _solve_jax_dg_matvec(A, b, context, "cells")


def _solve_jax_rows(A, b, context=None):
    return _solve_jax_dg_matvec(A, b, context, "rows")


def _solve_jax_free(A, b, context=None):
    return _solve_jax_dg_matvec(A, b, context, "free")


def _solve_jax_vmap_block_jacobi(A, b, context=None):
    return _solve_jax_dg_matvec(A, b, context, "vmap", block_jacobi=True)


def _solve_jax_rows_block_jacobi(A, b, context=None):
    return _solve_jax_dg_matvec(A, b, context, "rows", block_jacobi=True)


def _solve_jax_free_block_jacobi(A, b, context=None):
    return _solve_jax_dg_matvec(A, b, context, "free", block_jacobi=True)




"""SPD solver variants. Untested: paste into the module that holds the originals.

Relies on its names: np, cp, cp_sparse, cp_spla, nvmath, time, _cudss_dtype_code.
All take (A, b, context=None), return (x, timings) or (None, message).
Real matrices and a single RHS. Caching variants need `context` to be a dict.
"""


# ---------------------------------------------------------------- shared helpers
def _canonical_csr(A):
    """CSR with sorted, unique int32 indices. Never modifies the caller's A."""
    csr = A.tocsr()
    if not csr.has_canonical_format:
        csr = csr.copy()
        csr.sum_duplicates()
    if max(csr.nnz, csr.shape[0]) > np.iinfo(np.int32).max:
        raise OverflowError("matrix too large for int32 indices")
    if csr.dtype.kind == "c":
        raise TypeError("these variants handle real matrices only")
    if csr.dtype not in (np.float32, np.float64):
        csr = csr.astype(np.float64)
    return csr


class _Cudss:
    """Owns the cuDSS objects and the GPU buffers they point to."""

    def __init__(self, cudss, mat, spd=True, settings=()):
        self.cudss, self._cleanup = cudss, []
        try:
            self.A = cp_sparse.csr_matrix(mat)
            n = mat.shape[0]
            self.b = cp.zeros(n, dtype=mat.dtype)
            self.x = cp.zeros(n, dtype=mat.dtype)

            self.handle = cudss.create()
            self._cleanup.append(lambda: cudss.destroy(self.handle))
            self.config = cudss.config_create()
            self._cleanup.append(lambda: cudss.config_destroy(self.config))
            self.data = cudss.data_create(self.handle)
            self._cleanup.append(lambda: cudss.data_destroy(self.handle, self.data))

            for name, value in settings:
                param = getattr(cudss.ConfigParam, name)
                buf = np.array([value], dtype=cudss.get_config_param_dtype(param))
                cudss.config_set(self.config, param, buf.ctypes.data, buf.nbytes)

            value_type = _cudss_dtype_code(self.A.dtype, cudss)
            self.mat_a = cudss.matrix_create_csr(
                n, n, int(self.A.nnz),
                int(self.A.indptr.data.ptr), 0,
                int(self.A.indices.data.ptr), int(self.A.data.data.ptr),
                _cudss_dtype_code(self.A.indptr.dtype, cudss),
                _cudss_dtype_code(self.A.indices.dtype, cudss),
                value_type,
                int(cudss.MatrixType.SPD if spd else cudss.MatrixType.GENERAL),
                int(cudss.MatrixViewType.LOWER if spd else cudss.MatrixViewType.FULL),
                int(cudss.IndexBase.ZERO),
            )
            self._cleanup.append(lambda m=self.mat_a: cudss.matrix_destroy(m))
            self.mat_b, self.mat_x = (
                self._dense(v, n, value_type) for v in (self.b, self.x)
            )
        except Exception:
            self.close()
            raise

    def _dense(self, v, n, value_type):
        m = self.cudss.matrix_create_dn(
            n, 1, n, int(v.data.ptr), value_type, int(self.cudss.Layout.COL_MAJOR)
        )
        self._cleanup.append(lambda: self.cudss.matrix_destroy(m))
        return m

    def run(self, phase):
        self.cudss.execute(self.handle, phase, self.config, self.data,
                           self.mat_a, self.mat_x, self.mat_b)

    def info(self):
        """Nonzero after factorization usually means a non-positive pivot."""
        value = np.zeros(1, dtype=np.int32)
        written = np.zeros(1, dtype=np.uintp)
        self.cudss.data_get(self.handle, self.data, self.cudss.DataParam.INFO,
                            value.ctypes.data, value.nbytes, written.ctypes.data)
        return int(value[0])

    def factorize(self, analyze=True):
        if analyze:
            self.run(self.cudss.Phase.ANALYSIS)
        self.run(self.cudss.Phase.FACTORIZATION)
        return self.info()

    def solve(self, rhs):
        self.b[:] = rhs
        self.run(self.cudss.Phase.SOLVE)
        return self.x

    def close(self):
        cp.cuda.Stream.null.synchronize()
        while self._cleanup:
            self._cleanup.pop()()


def _import_cudss():
    if cp is None or nvmath is None:
        return None, "CuPy and/or nvmath-python not installed"
    try:
        from nvmath.bindings import cudss
    except ImportError:
        return None, "nvmath.bindings.cudss unavailable"
    return cudss, None


def _cudss_one_shot(A, b, spd=True, lower_only=False, settings=()):
    cudss, error = _import_cudss()
    if error:
        return None, error

    t0 = time.perf_counter()
    mat = _canonical_csr(A)
    if lower_only:
        from scipy.sparse import tril
        mat = tril(mat, format="csr")
    solver = _Cudss(cudss, mat, spd, settings)
    try:
        b_gpu = cp.asarray(b, dtype=mat.dtype).reshape(-1)
        cp.cuda.Stream.null.synchronize()
        t_h2d = time.perf_counter() - t0

        t0 = time.perf_counter()
        status = solver.factorize()
        if status:
            return None, f"cuDSS factorization failed, info={status}"
        x_gpu = solver.solve(b_gpu)
        cp.cuda.Stream.null.synchronize()
        t_solve = time.perf_counter() - t0

        t0 = time.perf_counter()
        x = cp.asnumpy(x_gpu)
        t_d2h = time.perf_counter() - t0
    finally:
        solver.close()
    return x, {"prep": t_h2d, "solve": t_solve, "fetch": t_d2h}


# ---------------------------------------------------------------- cuDSS variants
def _solve_cudss_v0_clean(A, b, context=None):
    """Control: same GENERAL/FULL setup as the original, on the shared code."""
    return _cudss_one_shot(A, b, spd=False)


def _solve_cudss_v1_spd(A, b, context=None):
    """SPD + LOWER view."""
    return _cudss_one_shot(A, b)


def _solve_cudss_v2_tril(A, b, context=None):
    """v1, uploading only the lower triangle."""
    return _cudss_one_shot(A, b, lower_only=True)


def _solve_cudss_v3_amd(A, b, context=None):
    """v1 with reordering algorithm 3 (AMD; check for your cuDSS version)."""
    return _cudss_one_shot(A, b, settings=[("REORDERING_ALG", 3)])


def _solve_cudss_v4_hybrid_exec(A, b, context=None):
    """v1 with host+GPU execution; aimed at small matrices."""
    return _cudss_one_shot(A, b, settings=[("HYBRID_EXECUTE_MODE", 1)])


def _solve_cudss_v5_refine(A, b, context=None):
    """v1 plus 2 refinement steps: tests accuracy cost, not a speed-up."""
    return _cudss_one_shot(A, b, settings=[("IR_N_STEPS", 2)])


def _solve_cudss_v6_cached(A, b, context=None):
    """v1 reusing analysis/factorization stored in context."""
    if not isinstance(context, dict):
        return _cudss_one_shot(A, b)
    cudss, error = _import_cudss()
    if error:
        return None, error

    t0 = time.perf_counter()
    mat = _canonical_csr(A)
    cache = context.get("cudss_v6")
    same_pattern = (
        cache is not None
        and cache["solver"].A.shape == mat.shape
        and cache["solver"].A.dtype == mat.dtype
        and np.array_equal(cache["indptr"], mat.indptr)
        and np.array_equal(cache["indices"], mat.indices)
    )
    same_values = same_pattern and np.array_equal(cache["values"], mat.data)
    if not same_pattern:
        release_cudss_cache(context, "cudss_v6")
        cache = {"solver": _Cudss(cudss, mat),
                 "indptr": mat.indptr.copy(), "indices": mat.indices.copy()}
    solver = cache["solver"]
    if same_pattern and not same_values:
        solver.A.data.set(mat.data)
    b_gpu = cp.asarray(b, dtype=mat.dtype).reshape(-1)
    cp.cuda.Stream.null.synchronize()
    t_h2d = time.perf_counter() - t0

    t0 = time.perf_counter()
    if not same_values:
        context.pop("cudss_v6", None)  # not valid until factorization succeeds
        try:
            status = solver.factorize(analyze=not same_pattern)
        except Exception:
            solver.close()
            raise
        if status:
            solver.close()
            return None, f"cuDSS factorization failed, info={status}"
        cache["values"] = mat.data.copy()
        context["cudss_v6"] = cache
    x_gpu = solver.solve(b_gpu)
    cp.cuda.Stream.null.synchronize()
    t_solve = time.perf_counter() - t0

    t0 = time.perf_counter()
    x = cp.asnumpy(x_gpu)
    t_d2h = time.perf_counter() - t0
    return x, {"prep": t_h2d, "solve": t_solve, "fetch": t_d2h}


def release_cudss_cache(context, key="cudss_v6"):
    """Call when done with a matrix, to free GPU memory."""
    cache = context.pop(key, None)
    if cache:
        cache["solver"].close()


def _solve_cudss_v7_mixed(A, b, context=None):
    """float32 Cholesky as preconditioner for float64 CG."""
    cudss, error = _import_cudss()
    if error:
        return None, error

    t0 = time.perf_counter()
    mat = _canonical_csr(A).astype(np.float64)
    A_gpu = cp_sparse.csr_matrix(mat)
    b_gpu = cp.asarray(b, dtype=np.float64).reshape(-1)
    solver = _Cudss(cudss, mat.astype(np.float32))
    try:
        cp.cuda.Stream.null.synchronize()
        t_h2d = time.perf_counter() - t0

        t0 = time.perf_counter()
        status = solver.factorize()
        if status:
            return None, f"float32 factorization failed, info={status}"

        def precond(r):
            return solver.solve(r.astype(np.float32)).astype(np.float64)

        x_gpu = cp.zeros_like(b_gpu)
        r = b_gpu.copy()
        tol = 1e-12 * float(cp.linalg.norm(b_gpu))
        converged = float(cp.linalg.norm(r)) <= tol
        if not converged:
            z = precond(r)
            p, rz = z.copy(), cp.vdot(r, z)
            for _ in range(50):
                q = A_gpu @ p
                alpha = rz / cp.vdot(p, q)
                x_gpu += alpha * p
                r -= alpha * q
                converged = float(cp.linalg.norm(r)) <= tol
                if converged:
                    break
                z = precond(r)
                rz_new = cp.vdot(r, z)
                p = z + (rz_new / rz) * p
                rz = rz_new
        if not converged:
            return None, "mixed-precision refinement did not converge"
        cp.cuda.Stream.null.synchronize()
        t_solve = time.perf_counter() - t0

        t0 = time.perf_counter()
        x = cp.asnumpy(x_gpu)
        t_d2h = time.perf_counter() - t0
    finally:
        solver.close()
    return x, {"prep": t_h2d, "solve": t_solve, "fetch": t_d2h}


# ---------------------------------------------------------------- CG variants
def _cg_run(A, b, solve_fn):
    """Common transfer/timing. solve_fn(A_gpu, b_gpu) -> (x_gpu, info)."""
    if cp is None:
        return None, "CuPy is not installed"
    t0 = time.perf_counter()
    A_gpu = cp_sparse.csr_matrix(_canonical_csr(A))
    b_gpu = cp.asarray(b, dtype=A_gpu.dtype).reshape(-1)
    cp.cuda.Stream.null.synchronize()
    t_h2d = time.perf_counter() - t0

    t0 = time.perf_counter()
    x_gpu, info = solve_fn(A_gpu, b_gpu)  # preconditioner setup is in "solve"
    cp.cuda.Stream.null.synchronize()
    t_solve = time.perf_counter() - t0

    t0 = time.perf_counter()
    x = cp.asnumpy(x_gpu)
    t_d2h = time.perf_counter() - t0
    return x, {"prep": t_h2d, "solve": t_solve, "fetch": t_d2h,
               "note": f"cg info={info}"}


def _operator(A_gpu, matvec):
    return cp_spla.LinearOperator(A_gpu.shape, matvec=matvec, dtype=A_gpu.dtype)


def _solve_cg_v1_jacobi(A, b, context=None):
    """CuPy CG with diagonal preconditioner."""
    def solve(A_gpu, b_gpu):
        inv_d = 1.0 / A_gpu.diagonal()
        M = _operator(A_gpu, lambda r: inv_d * r)
        return cp_spla.cg(A_gpu, b_gpu, M=M, rtol=1e-7, maxiter=1000)
    return _cg_run(A, b, solve)


def _solve_cg_v2_chebyshev(A, b, context=None):
    """Jacobi-scaled Chebyshev polynomial preconditioner (SpMV only)."""
    def solve(A_gpu, b_gpu, degree=4):
        inv_d = 1.0 / A_gpu.diagonal()
        # Gershgorin upper bound on the spectrum of D^-1 A
        lmax = float((inv_d * (abs(A_gpu) @ cp.ones_like(b_gpu))).max())
        lmin = lmax / 30.0  # heuristic, worth tuning
        theta, delta = (lmax + lmin) / 2, (lmax - lmin) / 2
        sigma = theta / delta

        def apply(r):
            rho = 1.0 / sigma
            d = inv_d * r / theta
            z = d.copy()
            for _ in range(degree - 1):
                rho_new = 1.0 / (2 * sigma - rho)
                d = (rho_new * rho) * d + (2 * rho_new / delta) * (
                    inv_d * (r - A_gpu @ z))
                z += d
                rho = rho_new
            return z

        return cp_spla.cg(A_gpu, b_gpu, M=_operator(A_gpu, apply),
                          rtol=1e-7, maxiter=1000)
    return _cg_run(A, b, solve)


def _solve_cg_v3_few_syncs(A, b, context=None):
    """Own Jacobi PCG: convergence checked every 10 iterations."""
    def solve(A_gpu, b_gpu, maxiter=1000, check_every=10):
        inv_d = 1.0 / A_gpu.diagonal()
        x = cp.zeros_like(b_gpu)
        r = b_gpu.copy()
        p = inv_d * r
        rz = cp.vdot(r, p)
        tol2 = (1e-7 ** 2) * float(cp.vdot(b_gpu, b_gpu))
        if float(cp.vdot(r, r)) <= tol2:
            return x, 0
        for k in range(1, maxiter + 1):
            q = A_gpu @ p
            pq = cp.vdot(p, q)
            alpha = cp.where(pq != 0, rz / pq, 0)  # no 0/0 past convergence
            x += alpha * p
            r -= alpha * q
            z = inv_d * r
            rz_new = cp.vdot(r, z)
            p = z + cp.where(rz != 0, rz_new / rz, 0) * p
            rz = rz_new
            if k % check_every == 0 or k == maxiter:
                if float(cp.vdot(r, r)) <= tol2:
                    return x, 0
        return x, maxiter
    return _cg_run(A, b, solve)


def _solve_cg_v4_warm_start(A, b, context=None):
    """v1 starting from the previous solution held in context."""
    def solve(A_gpu, b_gpu):
        x0 = context.get("cg_x0") if isinstance(context, dict) else None
        if x0 is not None and (x0.shape != b_gpu.shape or x0.dtype != b_gpu.dtype):
            x0 = None
        inv_d = 1.0 / A_gpu.diagonal()
        M = _operator(A_gpu, lambda r: inv_d * r)
        x, info = cp_spla.cg(A_gpu, b_gpu, x0=x0, M=M, rtol=1e-7, maxiter=1000)
        if isinstance(context, dict) and info == 0:
            context["cg_x0"] = x.copy()
        return x, info
    return _cg_run(A, b, solve)


SOLVER_FNS = {
    "scipy": _solve_scipy,
    "cholmod": _solve_cholmod,
    "cudss": _solve_cudss,
    "cusparse_cg": _solve_cusparse_cg,
    "jax_amg": _solve_jax_amg,
    "cg": _solve_cg,
    "my_cg": _solve_my_cg,
    "jax_cg_bcsr": _solve_jax_bcsr,
    "jax_cg_jacobi": _solve_jax_jacobi,
    "jax_cg_block_jacobi": _solve_jax_block_jacobi,
    "jax_cg_vmap": _solve_jax_vmap,
    "jax_cg_segment": _solve_jax_segment,
    "jax_cg_cells": _solve_jax_cells,
    "jax_cg_rows": _solve_jax_rows,
    "jax_cg_free": _solve_jax_free,
    "jax_cg_vmap_block_jacobi": _solve_jax_vmap_block_jacobi,
    "jax_cg_rows_block_jacobi": _solve_jax_rows_block_jacobi,
    "jax_cg_free_block_jacobi": _solve_jax_free_block_jacobi,
    "cudss_v0_clean":_solve_cudss_v0_clean,
    "cudss_v1_spd":_solve_cudss_v1_spd,
    "cudss_v2_tril":_solve_cudss_v2_tril,
    "cudss_v3_amd":_solve_cudss_v3_amd,
    "cudss_v4_hybrid_exec":_solve_cudss_v4_hybrid_exec,
    "cudss_v5_refine":_solve_cudss_v5_refine,
    "cudss_v6_cached":_solve_cudss_v6_cached,
    "cudss_v7_mixed":_solve_cudss_v7_mixed,
    "cg_v1_jacobi":_solve_cg_v1_jacobi,
    "cg_v2_chebyshev":_solve_cg_v2_chebyshev,
    "cg_v3_few_syncs":_solve_cg_v3_few_syncs,
    "cg_v4_warm_start":_solve_cg_v4_warm_start,
}


def solve_system(A, b, solver="scipy", context=None):
    """Solve Ax = b. Returns (x, timings), or (None, reason) if skipped."""
    if solver not in SOLVER_FNS:
        raise ValueError(f"Unknown solver: {solver}")
    return SOLVER_FNS[solver](A, b, context=context)


# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------


def benchmark_kernels():
    """Check and time the assembly and mat-vec kernels.

    Returns (failed checks, mesh_ops, assembled reference problem).
    """
    section("Setup")
    failures = []

    mesh = timed("Mesh generation", lambda: make_mesh(MESH_SIZE))
    mesh_ops = timed("Mesh ops", lambda: MeshOps(mesh, DEGREE))
    dims, mesh_data = timed("Mesh data", mesh_ops.build_mesh_data)

    problem = Poisson(mesh_ops, PARAMS)
    timed("Block indices", problem._assemble_ij)

    # Separate instance, so the reference does not touch the kernels' inputs
    reference = Poisson(mesh_ops, PARAMS)
    timed("Reference assembly", reference.assemble)
    A_ref = reference.stiff_mat.tocsr()
    M_ref = scipy.sparse.csr_matrix(reference.mass_mat)

    info("Degree / mesh size", f"{DEGREE} / {MESH_SIZE}")
    info("Elements / nodes per element", f"{dims.K} / {dims.Np}")
    print_matrix_diagnostics(A_ref)

    section("Kernels (times in ms, errors relative to the reference)")

    header(
        f"Assembly (reps={ASSEMBLY_REPS})",
        "first",
        "median",
        "mean",
        "err stiff",
        "err mass",
        "status",
    )
    # Kernels return the mass as (K, Np, Np) blocks on the diagonal
    diag_ij = np.repeat(np.arange(dims.K)[:, None], 2, axis=1)
    pb1 = Poisson(mesh_ops, PARAMS, "v1")
    pb2 = Poisson(mesh_ops, PARAMS, "v2")
    pb3 = Poisson(mesh_ops, PARAMS, "v3")
    pb4 = Poisson(mesh_ops, PARAMS, "v4")

    def wrapper(pb):
        def _do(*_):
            pb._block_assemble()
            return pb.mass, pb.stiff
        return _do

    for fn in (
        block_assemble_kernel,
        block_assemble_kernel_v2,
        block_assemble_kernel_v3,
        block_assemble_kernel_v4,
        wrapper(pb1),
        wrapper(pb2),
        wrapper(pb3),
        wrapper(pb4),
    ):
        args = (mesh_data, PARAMS["penalty"], dims)
        times = bench(fn, *args, reps=ASSEMBLY_REPS)
        m, s = fn(*args)
        err_s = compare(to_scipy(problem.ij, s, dims.K), A_ref)
        ok = passes(err_s, s.dtype)
        err_m = None  # stays None (FAIL) if the blocks have an unexpected shape
        if m.shape == (dims.K, dims.Np, dims.Np):
            err_m = compare(to_scipy(diag_ij, m, dims.K), M_ref)
        ok = ok and passes(err_m, m.dtype)
        row(fn.__name__, *map(ms, times), sci(err_s), sci(err_m), status(ok))
        if not ok:
            failures.append(fn.__name__)


    # TODO: add a section testing the method of Poisson (pb1 to pb4)
    # assemble_rhs(self, rhs_fn, bc_fn)
    rhs_ref = np.asarray(reference.assemble_rhs(rhs_fn, bc_fn)).reshape(-1)
    header(
        f"RHS assembly (reps={2*ASSEMBLY_REPS})",
        "first",
        "median",
        "mean",
        "error",
        "status",
    )
    for label, pb in (
        ("pb1.assemble_rhs", pb1),
        ("pb2.assemble_rhs", pb2),
        ("pb3.assemble_rhs", pb3),
        ("pb4.assemble_rhs", pb4),
    ):
        def _rhs(*_, pb=pb):
            return pb.assemble_rhs(rhs_fn, bc_fn)

        times = bench(_rhs, reps=2*ASSEMBLY_REPS)
        rhs_val = np.asarray(_rhs()).reshape(-1)
        err = compare(rhs_val, rhs_ref)
        ok = passes(err, rhs_val.dtype)
        row(label, *map(ms, times), sci(err), status(ok))
        if not ok:
            failures.append(label)

    # The block-based mat-vecs below use the blocks of the last kernel (v4)
    n_dofs = dims.K * dims.Np
    x = jnp.asarray(np.random.default_rng(0).standard_normal(n_dofs))
    y_ref = A_ref @ np.asarray(x, dtype=np.float64)

    def run(fn, *args, label=None):
        name = label or fn.__name__
        times = bench(fn, *args, reps=MATVEC_REPS)
        y = fn(*args)
        err = compare(y, y_ref)
        ok = passes(err, y.dtype)
        row(name, *map(ms, times), sci(err), status(ok))
        if not ok:
            failures.append(name)

    header(
        f"Mat-vec (reps={MATVEC_REPS})", "first", "median", "mean", "error", "status"
    )
    ij = jnp.array(problem.ij)
    for fn in (matvec_vmap, matvec_segment):
        run(fn, x, ij, s, dims.Np)

    diag, neigh = to_cell_blocks(mesh_data, s)
    run(matvec_cells, x, diag, neigh, mesh_data.e2e)

    A_rows = to_row_blocks(diag, neigh)
    cols = jnp.concatenate([jnp.arange(dims.K)[:, None], mesh_data.e2e], axis=1)
    run(matvec_rows, x, A_rows, cols)

    for tol in DROP_TOLS:
        bcoo, bcsr = to_jsparse(ij, s, dims.K, drop_tol=tol)
        for fn, M in ((matvec_bcoo, bcoo), (matvec_bcsr, bcsr)):
            run(fn, x, M, label=f"{fn.__name__} drop={tol} nnz={M.nse}")

    table = make_matfree(mesh_data, PARAMS["penalty"], dims)
    run(matvec_free, x, table)


    for label in ("vmap", "segment", "cells", "rows", "free"):
        pb = Poisson(mesh_ops, PARAMS, matvec_version=label)
        pb._block_assemble()
        run(pb.matvec, x, label=f"pb.{label}")

    # Keep the actual v4 stiffness blocks and mesh connectivity for the
    # solver-level matrix-free / block-matvec experiments.  These are from
    # the same PyNDG problem that was checked against Poisson.assemble().
    solver_context = {
        "mesh_data": mesh_data,
        "dims": dims,
        "ij": problem.ij,
        "blocks": s,
        "penalty": PARAMS["penalty"],
    }
    return failures, mesh_ops, reference, solver_context


# --- benchmark_solvers ---
def benchmark_solvers(mesh_ops, problem, solver_context=None):
    """Time the linear solvers and compare them with the first successful one."""
    section("Linear solvers (times in ms)")
    info("JAX backend", jax.default_backend())
    info("JAX x64", jax.config.read("jax_enable_x64"))
    rhs = timed(
        "RHS assembly",
        lambda: problem.assemble_rhs(rhs_fn, bc_fn).flatten(order="F"),
    )
    rhs = np.array(rhs)
    A = problem.stiff_mat
    M = problem.mass_mat
    u_ex = sol_fn(mesh_ops.xyz).flatten(order="F")

    def l2_norm(v):
        return np.sqrt(v @ (M @ v))

    header(
        "Solve",
        "reps",
        "first",
        "mean",
        "prep",
        "solve",
        "fetch",
        "residual",
        "L2 error",
        "status",
    )
    failures, notes = [], []

    for solver in SOLVERS:
        t0 = time.perf_counter()
        x, extra = solve_system(A, rhs, solver=solver, context=solver_context)
        first = time.perf_counter() - t0
        if x is None:
            row(solver, *["-"] * 8, "SKIP")
            notes.append(f"{solver}: {extra}")
            continue
        if "note" in extra:
            notes.append(f"{solver}: {extra['note']}")

        later_times = []
        loop_start = time.perf_counter()
        while time.perf_counter() - loop_start < SOLVER_MAX_TIME - first:
            t0 = time.perf_counter()
            solve_system(A, rhs, solver=solver, context=solver_context)
            later_times.append(time.perf_counter() - t0)

        reps = 1 + len(later_times)
        mean_later = float(np.mean(later_times)) if later_times else None

        x = np.asarray(x).reshape(-1)
        residual = np.linalg.norm(A @ x - rhs) / np.linalg.norm(rhs)
        l2_err = l2_norm(x - u_ex) / l2_norm(u_ex)

        ok = np.isfinite(residual) and residual <= SOLVER_RESIDUAL_TOL
        if not ok:
            failures.append(solver)

        times = [ms(extra.get(key)) for key in ("prep", "solve", "fetch")]
        row(
            solver,
            str(reps),
            ms(first),
            ms(mean_later),
            *times,
            sci(residual),
            sci(l2_err),
            status(ok),
        )

    for note in notes:
        print(f"  note  {note}")

    return failures


def main():
    failures, mesh_ops, problem, solver_context = benchmark_kernels()
    failures += benchmark_solvers(mesh_ops, problem, solver_context)

    if failures:
        raise SystemExit("\nFAILED checks:\n  " + "\n  ".join(failures))
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
