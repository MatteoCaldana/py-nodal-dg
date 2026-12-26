import argparse
from collections import defaultdict
from dataclasses import dataclass
from functools import partial
import time

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp

from pyndg.mesh import Mesh
from pyndg.mesh.bc import BC
from pyndg.mesh.generate import generate_box_mesh, generate_rectangular_mesh
from pyndg.ops.meshops import MeshOps
from pyndg.physics.poisson import Poisson

jax.config.update("jax_enable_x64", True)

try:
    import cupy as cp
    import cupyx.scipy.sparse as cpsp
    from nvmath.sparse import advanced as cudss

    USE_CUDSS = jax.default_backend() == "gpu"
except ImportError:
    USE_CUDSS = False

if not USE_CUDSS:
    from sksparse.cholmod import cho_factor

THETA = {"cn": 0.5, "be": 1.0}

# Global profiler state:
# - stack: active (key, t0) entries
# - incl: total elapsed time per label
# - counts: call count per label
_PROF = {
    "stack": [],
    "incl": defaultdict(float),
    "counts": defaultdict(int),
}
# Global cache for cuDSS solvers so they stay alive outside a context manager
_SPD_CACHE: dict[int, tuple] = {}


def _sync(x=None) -> None:
    if isinstance(x, jax.Array):
        jax.block_until_ready(x)
    if USE_CUDSS:
        cp.cuda.get_current_stream().synchronize()


def prof_reset() -> None:
    _PROF["stack"].clear()
    _PROF["incl"].clear()
    _PROF["counts"].clear()


def prof_start(key: str, sync_obj=None) -> None:
    _sync(sync_obj)
    _PROF["stack"].append([key, time.perf_counter()])


def prof_stop(key: str, sync_obj=None) -> None:
    _sync(sync_obj)
    entry_key, t0 = _PROF["stack"].pop()
    assert entry_key == key, f"Profiler mismatch: expected {entry_key!r}, got {key!r}"
    _PROF["incl"][key] += time.perf_counter() - t0
    _PROF["counts"][key] += 1


def _prof_hierarchy() -> tuple[list[str], dict[str, list[str]], dict[str, float]]:
    incl: dict[str, float] = _PROF["incl"]
    children: dict[str, set[str]] = defaultdict(set)
    roots: list[str] = []

    for key in incl:
        if "." in key:
            parent = key.rsplit(".", 1)[0]
            if parent in incl:
                children[parent].add(key)
            else:
                roots.append(key)
        else:
            roots.append(key)

    exclusive: dict[str, float] = {}
    for key, total_t in incl.items():
        kids_t = sum(incl[c] for c in children.get(key, ()))
        exclusive[key] = max(0.0, total_t - kids_t)

    sorted_children = {
        p: sorted(kids, key=lambda c: -incl[c]) for p, kids in children.items()
    }
    return sorted(roots, key=lambda k: -incl[k]), sorted_children, exclusive


def print_prof_summary() -> None:
    incl: dict[str, float] = _PROF["incl"]
    counts: dict[str, int] = _PROF["counts"]
    if not incl:
        return

    roots, children, exclusive = _prof_hierarchy()
    total = sum(incl[r] for r in roots) or 1.0

    print("\n--- Profiling summary ---")
    print(
        f"{'Section':<38} {'Incl (s)':>10} {'Excl (s)':>10} {'Share':>8} {'Calls':>8}"
    )

    def _show(key: str, depth: int) -> None:
        indent = "  " * depth
        label = f"{indent}{key.rsplit('.', 1)[-1] if depth else key}"
        v = incl[key]
        excl = exclusive[key]
        print(
            f"{label:<38} {v:10.4f} {excl:10.4f} {100.0 * v / total:7.1f}% {counts[key]:8d}"
        )
        for child in children.get(key, ()):
            _show(child, depth + 1)

    for root in roots:
        _show(root, 0)
    print(f"{'total_profiled (roots)':<38} {total:10.4f}")


@dataclass(frozen=True)  # hashable, so it can be a static jit argument
class HeatConfig:
    dim: int = 2
    degs: tuple[int, ...] = (1,)
    freq: float = 1.0
    alpha: float = 1.0
    t_start: float = 0.0
    t_end: float = 0.1
    dt: float = 1e-3
    integrator: str = "cn"  # "cn": Crank-Nicolson, "be": backward Euler
    penalty: float = 20.0
    ns: tuple[int, ...] = (4, 6, 8, 10)

    @property
    def theta(self) -> float:
        return THETA[self.integrator]


@jax.jit
def sol_fn(xyz: jax.Array, t: float, freq: float, alpha: float) -> jax.Array:
    """Manufactured solution of du/dt - alpha * Lap(u) = 0."""
    dim = xyz.shape[0]
    decay = jnp.exp(-alpha * dim * (freq * jnp.pi) ** 2 * t)
    return decay * jnp.prod(jnp.sin(freq * jnp.pi * xyz), axis=0)


def ic_fn(xyz: jax.Array, cfg: HeatConfig) -> jax.Array:
    return sol_fn(xyz, cfg.t_start, cfg.freq, cfg.alpha)


def rhs_fn(xyz: jax.Array, t: float, cfg: HeatConfig) -> jax.Array:
    """Source term f in du/dt - alpha * Lap(u) = f (zero for the decaying eigenmode)."""
    return jnp.zeros(xyz.shape[1:])


@partial(jax.jit, static_argnames="cfg")
def bc_fn(
    xyz: jax.Array,
    nxyz: jax.Array,
    maps: dict,
    t: float,
    cfg: HeatConfig,
) -> jax.Array:
    idx = jnp.concatenate(list(maps.values()))
    u = sol_fn(xyz, t, cfg.freq, cfg.alpha).ravel()
    return jnp.zeros_like(u).at[idx].set(u[idx]).reshape(xyz.shape[1:])


def to_dofs(field: jax.Array, Np: int) -> jax.Array:
    """Flatten a nodal field to the cell-contiguous DOF order of the block matrices."""
    if field.ndim == 2 and field.shape[0] == Np:  # (Np, K) -> (K, Np)
        field = field.T
    return field.ravel()


def clear_spd_cache() -> None:
    """Explicitly release cached cuDSS solvers."""
    for solver, _ in _SPD_CACHE.values():
        solver.close()
    _SPD_CACHE.clear()


def create_spd_backend(lhs: sp.spmatrix, rhs_op: sp.spmatrix):
    """Factorize the SPD matrix `lhs` once on the best available device.

    Returns (solve, rhs_op, from_jax, to_jax), with rhs_op on the solver's device.
    """
    prof_start("main.solve_heat.factorization")
    try:
        if not USE_CUDSS:
            factor = cho_factor(sp.csc_array(lhs), lower=True, order="amd")
            return factor.solve, rhs_op.tocsr(), np.asarray, jnp.asarray

        options = cudss.DirectSolverOptions(
            sparse_system_type=cudss.DirectSolverMatrixType.SPD,
            sparse_system_view=cudss.DirectSolverMatrixViewType.UPPER,
        )
        A = cpsp.csr_matrix(sp.triu(lhs, format="csr"))

        solver = cudss.DirectSolver(A, cp.zeros(A.shape[0]), options=options)
        solver.plan()
        solver.factorize()
        _SPD_CACHE[id(solver)] = (solver, A)

        def solve(b):
            solver.reset_operands(b=b)
            return solver.solve()

        return (
            solve,
            cpsp.csr_matrix(rhs_op.tocsr()),
            cp.from_dlpack,
            jax.dlpack.from_dlpack,
        )
    finally:
        prof_stop("main.solve_heat.factorization")


def solve_heat(poisson: Poisson, cfg: HeatConfig) -> jax.Array:
    """Theta-scheme integration of M du/dt + alpha * A u = F(t).

    (M + theta dt alpha A) u^{n+1} = (M - (1 - theta) dt alpha A) u^n
                                     + dt (theta F^{n+1} + (1 - theta) F^n)
    """
    prof_start("main.solve_heat")
    try:
        Np = poisson.mesh_ops.Np
        n_steps = max(1, round((cfg.t_end - cfg.t_start) / cfg.dt))
        dt = (cfg.t_end - cfg.t_start) / n_steps  # land exactly on t_end
        theta = cfg.theta

        M, A = poisson.mass_mat, cfg.alpha * poisson.stiff_mat
        lhs = M + theta * dt * A
        rhs_op = M - (1.0 - theta) * dt * A

        def load(t: float, prefix: str) -> jax.Array:
            # assemble_rhs returns M f + b_D(g) for -Lap(u) = f, so scale by alpha
            label = f"{prefix}.rhs_assembly"
            prof_start(label)
            out = None
            try:
                F = poisson.assemble_rhs(
                    lambda x: rhs_fn(x, t, cfg) / cfg.alpha,
                    partial(bc_fn, t=t, cfg=cfg),
                )
                out = cfg.alpha * to_dofs(F, Np)
                return out
            finally:
                prof_stop(label, sync_obj=out)

        u0 = to_dofs(ic_fn(jnp.asarray(poisson.mesh_ops.xyz), cfg), Np)

        solve, B, from_jax, to_jax = create_spd_backend(lhs, rhs_op)

        prof_start("main.solve_heat.np_jax_transfer", u0)
        u = from_jax(u0)
        prof_stop("main.solve_heat.np_jax_transfer")

        F_old = from_jax(load(cfg.t_start, "main.solve_heat"))

        prof_start("main.solve_heat.time_advancing")
        try:
            for n in range(1, n_steps + 1):
                F_new = from_jax(
                    load(cfg.t_start + n * dt, "main.solve_heat.time_advancing")
                )
                prof_start("main.solve_heat.time_advancing.linear_algebra")
                rhs = B @ u + dt * (theta * F_new + (1.0 - theta) * F_old)
                prof_stop("main.solve_heat.time_advancing.linear_algebra")

                prof_start("main.solve_heat.time_advancing.linear_solver")
                u = solve(rhs)
                prof_stop("main.solve_heat.time_advancing.linear_solver")
                F_old = F_new
        finally:
            prof_stop("main.solve_heat.time_advancing")

        prof_start("main.solve_heat.np_jax_transfer")
        out = to_jax(u)
        prof_stop("main.solve_heat.np_jax_transfer", sync_obj=out)
        return out
    finally:
        prof_stop("main.solve_heat")


def build_meshes(cfg: HeatConfig) -> list[Mesh]:
    if cfg.dim == 2:
        return [
            Mesh(*generate_rectangular_mesh(1.0, 1.0, n, structured=True)[:2])
            for n in cfg.ns
        ]
    if cfg.dim == 3:
        return [Mesh(*generate_box_mesh(1.0, 1.0, 1.0, n)) for n in cfg.ns]
    raise ValueError(f"Unsupported dimension: {cfg.dim}")


def comp_convergence(table: np.ndarray, hs: list[float]) -> np.ndarray:
    table = np.asarray(table, dtype=float)
    hs = np.asarray(hs, dtype=float)

    if table.ndim == 1:
        table = table[:, None]

    err_ratios = table[:-1, :] / table[1:, :]
    h_ratios = (hs[:-1] / hs[1:])[:, None]

    return np.log(err_ratios) / np.log(h_ratios)


def main_convergence(cfg: HeatConfig) -> None:
    prof_reset()
    prof_start("main")
    try:
        meshes = build_meshes(cfg)
        params = {"penalty": cfg.penalty, "bc_tags": {1: BC.Dirichlet}}

        l2_err_table = np.empty((len(meshes), len(cfg.degs)), dtype=float)
        hs = [mesh.inradius.max() for mesh in meshes]

        for i, mesh in enumerate(meshes):
            for j, deg in enumerate(cfg.degs):
                print(
                    f"dim={cfg.dim} N={deg} h={hs[i]:.2e} dt={cfg.dt:.2e} "
                    f"integrator={cfg.integrator} theta={cfg.theta}"
                )

                prof_start("main.mesh_ops")
                mesh_ops = MeshOps(mesh, deg)
                poisson = Poisson(mesh_ops, params, version="v4")
                prof_stop("main.mesh_ops")

                print("Assembling...")
                prof_start("main.assembly")
                poisson.assemble()
                prof_stop("main.assembly")

                print("Time-stepping...")
                uh = solve_heat(poisson, cfg)

                prof_start("main.error_eval")

                def l2_norm(x: jax.Array) -> float:
                    x = x.reshape(-1, mesh_ops.Np)
                    return float(
                        jnp.sqrt(jnp.einsum("ki,kij,kj->", x, poisson.mass, x))
                    )

                u_exact = to_dofs(
                    sol_fn(jnp.asarray(mesh_ops.xyz), cfg.t_end, cfg.freq, cfg.alpha),
                    mesh_ops.Np,
                )
                l2_err_table[i, j] = l2_norm(uh - u_exact) / l2_norm(u_exact)
                prof_stop("main.error_eval")

        print("Relative L2 error table:")
        print(l2_err_table)
        convergence = comp_convergence(l2_err_table, hs)
        print("Estimated convergence rates:")
        print(convergence)
    finally:
        prof_stop("main")

    print_prof_summary()


def main() -> None:
    # python 04_heat.py --dim 2 --deg 1 2 3 4 --ns 4 6 8 10 --dt 4e-5 --t-end 0.1 --freq 1.0
    # python 04_heat.py --dim 3 --deg 1 2 3 --ns 4 6 8 --dt 4e-5 --t-end 0.1 --freq 1.0

    parser = argparse.ArgumentParser()
    parser.add_argument("--dim", type=int, default=2, choices=[2, 3])
    parser.add_argument("--deg", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--ns", type=int, nargs="+", default=[4, 6, 8, 10])
    parser.add_argument("--dt", type=float, default=4e-5)
    parser.add_argument("--t-end", type=float, default=1e-1)
    parser.add_argument("--freq", type=float, default=1.0)
    parser.add_argument("--integrator", type=str, default="cn", choices=list(THETA))
    args = parser.parse_args()

    cfg = HeatConfig(
        dim=args.dim,
        degs=tuple(args.deg),
        dt=args.dt,
        t_end=args.t_end,
        integrator=args.integrator,
        freq=args.freq,
        ns=tuple(args.ns),
    )
    main_convergence(cfg)


if __name__ == "__main__":
    main()
