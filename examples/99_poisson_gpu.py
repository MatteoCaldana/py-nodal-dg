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
]

# Kernel benchmark
ASSEMBLY_REPS = 3
MATVEC_REPS = 50
DROP_TOLS = (None, 1e-12)  # use about 1e-6 in float32

# A check passes if the relative max-norm error is below TOL_FACTOR * machine eps
TOL_FACTOR = 1e4
# Same, for solutions against the reference solution (first solver that runs)
SOLVER_TOL = 1e-4

SOLVER_MAX_TIME = 5.0

# Output layout
NAME_WIDTH = 38
COL_WIDTH = 12


# ---------------------------------------------------------------------------
# Manufactured solution
# ---------------------------------------------------------------------------


def sol_fn(xyz):
    return np.prod(np.sin(FREQ * np.pi * xyz), axis=0)


def rhs_fn(xyz):
    return xyz.shape[0] * FREQ * FREQ * np.pi * np.pi * sol_fn(xyz)


def bc_fn(xyz, nxyz, maps):
    bc_eval = np.zeros(xyz.shape[1:])
    for bc in maps.values():
        bc_eval.flat[bc] = sol_fn(xyz.reshape(xyz.shape[0], -1)[:, bc])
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


def _solve_scipy(A, b):
    t0 = time.perf_counter()
    x = scipy.sparse.linalg.spsolve(A, b, use_umfpack=True)
    return x, {"solve": time.perf_counter() - t0}


def _solve_cholmod(A, b):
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


def _solve_cudss(A, b):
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
    t_h2d = time.perf_counter() - t0

    t0 = time.perf_counter()
    for phase in (
        cudss.Phase.ANALYSIS,
        cudss.Phase.FACTORIZATION,
        cudss.Phase.SOLVE,
    ):
        cudss.execute(handle, phase, config, data, mat_a, mat_x, mat_b)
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


def _solve_cusparse_cg(A, b):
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


def _solve_jax_amg(A, b):
    if jax_amg is None:
        return None, "jax_amg is not installed"
    return _solve_jax(A, b, jax_amg.solve)


def _solve_cg(A, b):
    def solve(A_jax, b_jax):
        return jax.scipy.sparse.linalg.cg(lambda v: A_jax @ v, b_jax, tol=1e-7)[0]

    return _solve_jax(A, b, solve)


def _solve_my_cg(A, b):
    def solve(A_jax, b_jax):
        return pcg(lambda v: A_jax @ v, b_jax, tol=1e-7).x

    return _solve_jax(A, b, solve)


SOLVER_FNS = {
    "scipy": _solve_scipy,
    "cholmod": _solve_cholmod,
    "cudss": _solve_cudss,
    "cusparse_cg": _solve_cusparse_cg,
    "jax_amg": _solve_jax_amg,
    "cg": _solve_cg,
    "my_cg": _solve_my_cg,
}


def solve_system(A, b, solver="scipy"):
    """Solve Ax = b. Returns (x, timings), or (None, reason) if skipped."""
    if solver not in SOLVER_FNS:
        raise ValueError(f"Unknown solver: {solver}")
    return SOLVER_FNS[solver](A, b)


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
    for fn in (
        block_assemble_kernel,
        block_assemble_kernel_v2,
        block_assemble_kernel_v3,
        block_assemble_kernel_v4,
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

    return failures, mesh_ops, reference


# --- benchmark_solvers ---
def benchmark_solvers(mesh_ops, problem):
    """Time the linear solvers and check them against the first one that runs."""
    section("Linear solvers (times in ms)")
    rhs = timed(
        "RHS assembly",
        lambda: problem.assemble_rhs(rhs_fn, bc_fn).flatten(order="F"),
    )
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
    )
    failures, notes = [], []

    for solver in SOLVERS:
        t0 = time.perf_counter()
        x, extra = solve_system(A, rhs, solver=solver)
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
            solve_system(A, rhs, solver=solver)
            later_times.append(time.perf_counter() - t0)

        reps = 1 + len(later_times)
        mean_later = float(np.mean(later_times)) if later_times else None

        residual = np.linalg.norm(A @ x - rhs) / np.linalg.norm(rhs)
        l2_err = l2_norm(x - u_ex) / l2_norm(u_ex)

        times = [ms(extra.get(key)) for key in ("prep", "solve", "fetch")]
        row(
            solver,
            str(reps),
            ms(first),
            ms(mean_later),
            *times,
            sci(residual),
            sci(l2_err),
        )

    for note in notes:
        print(f"  note  {note}")

    return failures


def main():
    failures, mesh_ops, problem = benchmark_kernels()
    failures += benchmark_solvers(mesh_ops, problem)

    if failures:
        raise SystemExit("\nFAILED checks:\n  " + "\n  ".join(failures))
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
