from pyndg.ops.meshops import MeshOps
from pyndg.mesh.bc import BC
from pyndg.physics.poisson import (
    Poisson,
    block_assemble_kernel,
    block_assemble_kernel_v2,
    block_assemble_kernel_v3,
    block_assemble_kernel_v4,
    matvec_vmap,
    matvec_segment,
    matvec_fori,
    to_cell_blocks,
    to_row_blocks,
    matvec_cells,
    matvec_rows,
    make_matfree,
    matvec_free
)
from pyndg.mesh.generate import generate_box_mesh
from pyndg.mesh import Mesh

import numpy as np
import jax
import jax.numpy as jnp
from jax.experimental import sparse as jsparse
import scipy.sparse
import scipy.sparse.linalg
import time

# Optional solver imports
try:
    import cupy as cp
    import cupyx.scipy.sparse as cp_sparse
    import cupyx.scipy.sparse.linalg as cp_spla
except ImportError:
    cp = None
    cp_sparse = None
    cp_spla = None

try:
    import cupyx.cusparse as cp_cusparse
except ImportError:
    cp_cusparse = None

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

np.set_printoptions(threshold=np.inf)
np.set_printoptions(linewidth=np.inf)

freq = 4.0


def sol_fn(xyz):
    return np.prod(np.sin(freq * np.pi * xyz), axis=0)


def rhs_fn(xyz):
    return xyz.shape[0] * freq * freq * np.pi * np.pi * sol_fn(xyz)


def bc_fn(xyz, nxyz, maps):
    bc_eval = np.zeros(xyz.shape[1:])
    for bc in maps.values():
        bc_eval.flat[bc] = sol_fn(xyz.reshape(xyz.shape[0], -1)[:, bc])
    return bc_eval


def print_matrix_diagnostics(A):
    A_csr = A.tocsr()
    csr_mb = (A_csr.data.nbytes + A_csr.indices.nbytes + A_csr.indptr.nbytes) / 1e6
    print(
        f"  Matrix: shape={A_csr.shape}, nnz={A_csr.nnz}, dtype={A_csr.dtype}, "
        f"idx={A_csr.indices.dtype}/{A_csr.indptr.dtype}, CSR={csr_mb:.2f} MB"
    )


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


def solve_system(A, b, solver="scipy"):
    """Solve Ax = b and report conversion + solve timings. Returns None if skipped."""
    if solver == "scipy":
        t0 = time.perf_counter()
        x = scipy.sparse.linalg.spsolve(A, b, use_umfpack=True)
        print(f"  [scipy] Solve: {time.perf_counter() - t0:.4f} [s]")
        return x

    elif solver == "cholmod":
        if cholmod_cholesky is None:
            print("  WARNING: scikit-sparse is not installed; skipping cholmod.")
            return None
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
        print(f"  [cholmod] CSR->CSC: {t_conv:.4f} [s] | Solve: {t_solve:.4f} [s]")
        return np.asarray(x).reshape(-1)

    elif solver == "cudss":
        if cp is None or nvmath is None:
            print("  WARNING: CuPy and/or nvmath-python not installed; skipping cudss.")
            return None
        try:
            from nvmath.bindings import cudss
        except ImportError:
            print("  WARNING: nvmath.bindings.cudss unavailable; skipping cudss.")
            return None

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

        csr_offsets = int(A_gpu.indptr.data.ptr)
        csr_offsets_end = 0
        csr_columns = int(A_gpu.indices.data.ptr)
        csr_values = int(A_gpu.data.data.ptr)

        # Signature: (nrows, ncols, nnz, row_start, row_end, col_indices,
        # values, offset_type, index_type, value_type, mtype, mview, index_base)
        mat_a = cudss.matrix_create_csr(
            n,
            n,
            int(A_gpu.nnz),
            csr_offsets,
            csr_offsets_end,
            csr_columns,
            csr_values,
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
        cudss.execute(handle, cudss.Phase.ANALYSIS, config, data, mat_a, mat_x, mat_b)
        cudss.execute(
            handle, cudss.Phase.FACTORIZATION, config, data, mat_a, mat_x, mat_b
        )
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
        print(
            f"  [cudss] CPU->GPU: {t_h2d:.4f} [s] | "
            f"Solve: {t_solve:.4f} [s] | GPU->CPU: {t_d2h:.4f} [s]"
        )
        return x

    elif solver == "cusparse_cg":
        if cp is None:
            print("  WARNING: CuPy is not installed; skipping cusparse_cg_ichol.")
            return None
        t0 = time.perf_counter()
        A_csr = A.tocsr()
        A_gpu = cp_sparse.csr_matrix(A_csr)
        b_gpu = cp.asarray(b, dtype=A_csr.dtype)
        cp.cuda.Stream.null.synchronize()
        t_h2d = time.perf_counter() - t0

        t0 = time.perf_counter()
        x_gpu, info = cp_spla.cg(A_gpu, b_gpu, rtol=1e-7, maxiter=1000)
        cp.cuda.Stream.null.synchronize()
        t_solve = time.perf_counter() - t0

        print(f"  [cusparse_cg] info: {info}")

        t0 = time.perf_counter()
        x = cp.asnumpy(x_gpu)
        t_d2h = time.perf_counter() - t0
        print(
            f"  [cusparse_cg] CPU->GPU: {t_h2d:.4f} [s] | "
            f"Solve: {t_solve:.4f} [s] | GPU->CPU: {t_d2h:.4f} [s]"
        )
        return x

    elif solver == "jax_amg":
        if jax_amg is None:
            print("  WARNING: jax_amg is not installed; skipping jax_amg.")
            return None
        t0 = time.perf_counter()
        A_jax = jsparse.BCOO.from_scipy_sparse(A)
        b_jax = jnp.asarray(b)
        A_jax.block_until_ready()
        b_jax.block_until_ready()
        t_h2d = time.perf_counter() - t0

        t0 = time.perf_counter()
        x_jax = jax_amg.solve(A_jax, b_jax)
        x_jax.block_until_ready()
        t_solve = time.perf_counter() - t0

        t0 = time.perf_counter()
        x = np.asarray(x_jax)
        t_d2h = time.perf_counter() - t0
        print(
            f"  [jax_amg] CPU->GPU (CSR->BCOO): {t_h2d:.4f} [s] | "
            f"Solve: {t_solve:.4f} [s] | GPU->CPU: {t_d2h:.4f} [s]"
        )
        return x

    elif solver == "cg":
        t0 = time.perf_counter()
        A_jax = jsparse.BCOO.from_scipy_sparse(A)
        b_jax = jnp.asarray(b)
        A_jax.block_until_ready()
        b_jax.block_until_ready()
        t_h2d = time.perf_counter() - t0

        t0 = time.perf_counter()
        x_jax, _ = jax.scipy.sparse.linalg.cg(lambda v: A_jax @ v, b_jax, tol=1e-7)
        x_jax.block_until_ready()
        t_solve = time.perf_counter() - t0

        t0 = time.perf_counter()
        x = np.asarray(x_jax)
        t_d2h = time.perf_counter() - t0
        print(
            f"  [cg] CPU->GPU (CSR->BCOO): {t_h2d:.4f} [s] | "
            f"Solve: {t_solve:.4f} [s] | GPU->CPU: {t_d2h:.4f} [s]"
        )
        return x

    else:
        raise ValueError(f"Unknown solver: {solver}")


def main():
    degs = [2]
    meshes = [Mesh(*generate_box_mesh(1.0, 1.0, 1.0, n)) for n in [8]]
    solvers = [
        "scipy",
        "cholmod",
        "cudss",
        "cusparse_cg",
        "jax_amg",
        "cg",
    ]

    params = {"penalty": 20.0, "bc_tags": {1: BC.Dirichlet}}

    l2_err_table = np.empty((len(meshes), len(degs)))
    hs = [mesh.inradius.max() for mesh in meshes]

    for i, mesh in enumerate(meshes):
        for j, deg in enumerate(degs):
            print(f"N={deg} h={hs[i]:.2e}")

            mesh_ops = MeshOps(mesh, deg)
            problem = Poisson(mesh_ops, params)

            print("Assembling...")
            t0 = time.time()
            problem.assemble()
            rhs = problem.assemble_rhs(rhs_fn, bc_fn)
            rhs_tmp = rhs.flatten(order="F")
            dt = time.time() - t0
            print(f"Assembled in {dt:.2f} [s]")
            print_matrix_diagnostics(problem.stiff_mat)

            def l2_norm(x):
                return np.sqrt(np.sum((x.T @ problem.mass) * x.T))

            uex = sol_fn(mesh_ops.xyz)

            for solver in solvers:
                print(f"Solving with {solver}...")
                t0 = time.time()
                uh = solve_system(problem.stiff_mat, rhs_tmp, solver=solver)
                if uh is None:
                    continue
                dt = time.time() - t0
                print(f"Total ({solver}) in {dt:.4f} [s]")

                uh = uh.reshape(mesh_ops.Np, mesh_ops.K, order="F")
                l2_err_table[i, j] = l2_norm(uh - uex) / l2_norm(uex)
                print(f"  L2 error: {l2_err_table[i, j]:.4e}")

    print(l2_err_table)


def bench(fn, *args, reps=10):
    times = []
    for _ in range(reps + 1):
        t0 = time.perf_counter()
        jax.block_until_ready(fn(*args))
        times.append(time.perf_counter() - t0)
    print(
        f"{fn.__name__}: first {times[0]:.4f}s, "
        f"later (median) {np.median(times[1:]):.4f}s "
        f"later (avg) {np.mean(times[1:]):.4f}s "
    )

from jax.experimental import sparse as jsparse


def to_jsparse(ij, stiff, K, drop_tol=None):
    """Host-side, run once. Returns (BCOO, BCSR)."""
    ij = np.asarray(ij)
    data = np.asarray(stiff)
    nb, Np, _ = data.shape
    n = K * Np
    local = np.arange(Np)

    rows = np.broadcast_to(
        ij[:, 0, None, None] * Np + local[None, :, None], (nb, Np, Np)
    ).ravel()
    cols = np.broadcast_to(
        ij[:, 1, None, None] * Np + local[None, None, :], (nb, Np, Np)
    ).ravel()
    data = data.ravel()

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

def main2():
    n = 8
    deg = 5

    t0 = time.perf_counter()
    mesh = Mesh(*generate_box_mesh(1.0, 1.0, 1.0, n))
    dt = time.perf_counter() - t0
    print(f"Mesh generated in: {dt:.2f}")
    print(f"  # elements: {mesh.e2e.shape[0]}")

    t0 = time.perf_counter()
    mesh_ops = MeshOps(mesh, deg)
    dt = time.perf_counter() - t0
    print(f"Mesh ops built in: {dt:.2f}")

    t0 = time.perf_counter()
    dims, mesh_data = mesh_ops.build_mesh_data()
    dt = time.perf_counter() - t0
    print(f"Mesh data built in: {dt:.2f}")

    params = {"penalty": 20.0, "bc_tags": {1: BC.Dirichlet}}
    problem = Poisson(mesh_ops, params)

    t0 = time.perf_counter()
    problem._assemble_ij()
    #problem.assemble()
    #rhs = problem.assemble_rhs(rhs_fn, bc_fn)
    dt = time.perf_counter() - t0
    print(f"Assembled in {dt:.2f} [s]")

    NR = 3

    mr, sr = block_assemble_kernel(mesh_data, params["penalty"], dims)

    for fn in [
        block_assemble_kernel,
        block_assemble_kernel_v2,
        block_assemble_kernel_v3,
        block_assemble_kernel_v4,
    ]:
        m, s = fn(mesh_data, params["penalty"], dims)

        ok1 = np.allclose(np.asarray(m), np.asarray(mr))
        ok2 = np.allclose(np.asarray(s), np.asarray(sr))
        print(f"Correctness check: {ok1 and ok2}")

        s.block_until_ready()
        t0 = time.perf_counter()
        for _ in range(NR):
            m, s = fn(mesh_data, params["penalty"], dims)
            s.block_until_ready()
        dt = time.perf_counter() - t0
        print(f"Assembled JAX {fn} in {dt/NR:.2f} [s]")

    NR = 50

    x = jnp.zeros(mesh_ops.K * mesh_ops.Np)
    ij = jnp.array(problem.ij)

    for fn in [
        matvec_vmap,
        matvec_segment,
        matvec_fori,
    ]:
        bench(fn, x, ij, s, dims.Np)
        y = fn(x, ij, s, dims.Np)
        y.block_until_ready()
        t0 = time.perf_counter()
        for _ in range(NR):
            y = fn(x, ij, s, dims.Np)
            y.block_until_ready()
        dt = time.perf_counter() - t0
        print(f"MatVec JAX {fn} in {dt/NR:.2f} [s]")

    diag, neigh = to_cell_blocks(mesh_data, s)
    A = to_row_blocks(diag, neigh)
    cols = jnp.concatenate([jnp.arange(dims.K)[:, None], mesh_data.e2e], axis=1)

    bench(matvec_vmap, x, ij, s, dims.Np)
    bench(matvec_cells, x, diag, neigh, mesh_data.e2e)
    bench(matvec_rows, x, A, cols)

    for tol in (None, 1e-12):  # use about 1e-6 in float32
        bcoo, bcsr = to_jsparse(ij, s, dims.K, drop_tol=tol)
        print(f"drop_tol={tol}, nnz={bcoo.nse}")
        for fn, M in ((matvec_bcoo, bcoo), (matvec_bcsr, bcsr)):
            bench(fn, x, M)


    table = make_matfree(mesh_data, params["penalty"], dims)
    bench(matvec_free, x, table)


if __name__ == "__main__":
    main2()
