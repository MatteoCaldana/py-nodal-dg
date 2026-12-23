from dataclasses import dataclass
from typing import Callable

from pyndg.mesh import Mesh
from pyndg.mesh.bc import BC
from pyndg.mesh.generate import generate_box_mesh, generate_rectangular_mesh
from pyndg.ops.meshops import MeshOps
from pyndg.physics.poisson import Poisson

import argparse
import numpy as np
import scipy.sparse
import scipy.sparse.linalg

np.set_printoptions(threshold=np.inf)
np.set_printoptions(linewidth=np.inf)


# TODO:
# - CHOLMOD from scikit sparse
# - cuSPARSE
# - jax-amg https://github.com/jx-wang-s-group/JAX-AMG



@dataclass
class HeatConfig:
    dim: int = 2
    degs: tuple[int, ...] = (1,)
    freq: float = 1.0
    alpha: float = 1.0
    t_start: float = 0.0
    t_end: float = 0.1
    dt: float = 1e-3
    integrator: str = "theta"  # "theta" or "ssp3"
    theta: float = 0.5  # 0.0: forward Euler, 0.5: Crank-Nicolson, 1.0: backward Euler
    penalty: float = 20.0
    nref_2d: int = 4
    box_ns_3d: tuple[int, ...] = (4, 6, 8, 10)


def sol_fn(xyz: np.ndarray, t: float, freq: float, alpha: float) -> np.ndarray:
    """Manufactured solution for du/dt - alpha * Lap(u) = rhs_fn with homogeneous source."""
    dim = xyz.shape[0]
    decay = np.exp(-alpha * dim * (freq * np.pi) ** 2 * t)
    return decay * np.prod(np.sin(freq * np.pi * xyz), axis=0)


def ic_fn(xyz: np.ndarray, cfg: HeatConfig) -> np.ndarray:
    return sol_fn(xyz, cfg.t_start, cfg.freq, cfg.alpha)


def rhs_fn(xyz: np.ndarray, t: float, cfg: HeatConfig) -> np.ndarray:
    """Source term f in du/dt - alpha * Lap(u) = f (zero for the decaying eigenmode above)."""
    return np.zeros(xyz.shape[1:], dtype=float)


def bc_fn(
    xyz: np.ndarray,
    nxyz: np.ndarray,
    maps: dict,
    t: float,
    cfg: HeatConfig,
) -> np.ndarray:
    bc_eval = np.zeros(xyz.shape[1:], dtype=float)
    u_exact = sol_fn(xyz, t, cfg.freq, cfg.alpha)
    flat_xyz = xyz.reshape(xyz.shape[0], -1)
    for bc_idx in maps.values():
        bc_eval.flat[bc_idx] = u_exact.reshape(-1)[bc_idx]
        _ = flat_xyz[:, bc_idx]  # kept for API parity with Poisson bc_fn
    return bc_eval


def build_meshes(cfg: HeatConfig) -> list[Mesh]:
    if cfg.dim == 2:
        e2v, vxy, _ = generate_rectangular_mesh(1.0, 1.0, n=4, structured=True)
        meshes = [Mesh(vxy, e2v)]
        for _ in range(cfg.nref_2d):
            meshes.append(meshes[-1].refine())
        return meshes
    if cfg.dim == 3:
        return [Mesh(*generate_box_mesh(1.0, 1.0, 1.0, n)) for n in cfg.box_ns_3d]
    raise ValueError(f"Unsupported dimension: {cfg.dim}")


def _get_block_mass(poisson: Poisson) -> np.ndarray:
    """Return element-local mass matrices with shape (K, Np, Np)."""
    return np.asarray(poisson.mass, dtype=float)


def _apply_mass_inv(mass_inv: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Apply per-element M_k^{-1} to rhs of shape (Np, K) without F-reshapes."""
    return np.einsum("kij,jk->ik", mass_inv, rhs)


def _assemble_bc_blk(
    poisson: Poisson,
    u_shape: tuple[int, ...],
    bc_eval_fn: Callable[[np.ndarray, np.ndarray, dict, float], np.ndarray],
    t: float,
) -> np.ndarray:
    bc_blk = np.asarray(
        poisson.assemble_rhs(
            lambda _xyz: np.zeros(u_shape, dtype=float),
            lambda xyz, nxyz, maps: bc_eval_fn(xyz, nxyz, maps, t),
        ),
        dtype=float,
    )
    if bc_blk.ndim == 1:
        bc_blk = bc_blk.reshape(u_shape, order="F")
    return bc_blk


def solve_heat_theta(
    mesh_ops: MeshOps,
    poisson: Poisson,
    cfg: HeatConfig,
    rhs_eval_fn: Callable[[np.ndarray, float], np.ndarray],
    bc_eval_fn: Callable[[np.ndarray, np.ndarray, dict, float], np.ndarray],
) -> np.ndarray:
    """Theta-method time integration using the DG stiffness and mass operators."""
    dt = cfg.dt
    theta = cfg.theta
    alpha = cfg.alpha

    n_steps = int(np.ceil((cfg.t_end - cfg.t_start) / dt))
    actual_dt = (cfg.t_end - cfg.t_start) / n_steps

    M = scipy.sparse.csc_matrix(poisson.mass_mat)
    S = scipy.sparse.csc_matrix(poisson.stiff_mat)

    # Note: sign convention of poisson.stiff_mat should match du/dt + alpha * S u = rhs.
    lhs = M + theta * actual_dt * alpha * S
    rhs_op = M - (1.0 - theta) * actual_dt * alpha * S
    lhs_lu = scipy.sparse.linalg.factorized(lhs)

    u = np.asarray(ic_fn(mesh_ops.xyz, cfg), dtype=float)
    t = cfg.t_start

    for _ in range(n_steps):
        t_next = t + actual_dt

        f_curr = np.asarray(rhs_eval_fn(mesh_ops.xyz, t), dtype=float).flatten(order="F")
        f_next = np.asarray(rhs_eval_fn(mesh_ops.xyz, t_next), dtype=float).flatten(order="F")

        bc_curr = _assemble_bc_blk(poisson, u.shape, bc_eval_fn, t).flatten(order="F")
        bc_next = _assemble_bc_blk(poisson, u.shape, bc_eval_fn, t_next).flatten(order="F")

        u_flat = u.flatten(order="F")
        b = (
            rhs_op @ u_flat
            + actual_dt
            * ((1.0 - theta) * (f_curr + alpha * bc_curr) + theta * (f_next + alpha * bc_next))
        )
        u_flat = lhs_lu(b)
        u = u_flat.reshape(mesh_ops.Np, mesh_ops.K, order="F")
        t = t_next

    return u


def solve_heat_ssp3(
    mesh_ops: MeshOps,
    poisson: Poisson,
    cfg: HeatConfig,
    rhs_eval_fn: Callable[[np.ndarray, float], np.ndarray],
    bc_eval_fn: Callable[[np.ndarray, np.ndarray, dict, float], np.ndarray],
) -> np.ndarray:
    """3-stage, 3rd-order SSP Runge-Kutta (Shu-Osher) using block-wise M^{-1}."""
    dt = cfg.dt
    alpha = cfg.alpha

    n_steps = int(np.ceil((cfg.t_end - cfg.t_start) / dt))
    actual_dt = (cfg.t_end - cfg.t_start) / n_steps

    mass = _get_block_mass(poisson)  # shape (K, Np, Np)
    mass_inv = np.linalg.inv(mass)
    S = scipy.sparse.csc_matrix(poisson.stiff_mat)

    u = np.asarray(ic_fn(mesh_ops.xyz, cfg), dtype=float)  # shape (Np, K)
    t = cfg.t_start

    def apply_stiff(u_blk: np.ndarray) -> np.ndarray:
        # Isolate pyndg's F-ordered stiffness indexing to one helper.
        su_flat = S @ u_blk.ravel(order="F")
        return su_flat.reshape(mesh_ops.Np, mesh_ops.K, order="F")

    def rhs_operator(u_blk: np.ndarray, t_stage: float) -> np.ndarray:
        f_blk = np.asarray(rhs_eval_fn(mesh_ops.xyz, t_stage), dtype=float)
        bc_blk = _assemble_bc_blk(poisson, u_blk.shape, bc_eval_fn, t_stage)
        residual = -alpha * apply_stiff(u_blk) + f_blk + alpha * bc_blk
        return _apply_mass_inv(mass_inv, residual)

    for _ in range(n_steps):
        u0 = u

        k1 = rhs_operator(u0, t)
        u1 = u0 + actual_dt * k1

        k2 = rhs_operator(u1, t + actual_dt)
        u2 = 0.75 * u0 + 0.25 * (u1 + actual_dt * k2)

        k3 = rhs_operator(u2, t + 0.5 * actual_dt)
        u = (u0 + 2.0 * (u2 + actual_dt * k3)) / 3.0

        t += actual_dt

    return u


def comp_convergence(table: np.ndarray, hs: list[float]) -> np.ndarray:
    table = np.asarray(table, dtype=float)
    hs = np.asarray(hs, dtype=float)

    if table.ndim == 1:
        table = table[:, None]

    err_ratios = table[:-1, :] / table[1:, :]
    h_ratios = (hs[:-1] / hs[1:])[:, None]

    return np.log(err_ratios) / np.log(h_ratios)


def main_convergence(cfg: HeatConfig) -> None:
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

            mesh_ops = MeshOps(mesh, deg)
            poisson = Poisson(mesh_ops, params)
            print("Assembling...")
            poisson.assemble()

            print("Time-stepping...")
            if cfg.integrator == "theta":
                uh = solve_heat_theta(
                    mesh_ops=mesh_ops,
                    poisson=poisson,
                    cfg=cfg,
                    rhs_eval_fn=lambda xyz, t: rhs_fn(xyz, t, cfg),
                    bc_eval_fn=lambda xyz, nxyz, maps, t: bc_fn(xyz, nxyz, maps, t, cfg),
                )
            elif cfg.integrator == "ssp3":
                uh = solve_heat_ssp3(
                    mesh_ops=mesh_ops,
                    poisson=poisson,
                    cfg=cfg,
                    rhs_eval_fn=lambda xyz, t: rhs_fn(xyz, t, cfg),
                    bc_eval_fn=lambda xyz, nxyz, maps, t: bc_fn(xyz, nxyz, maps, t, cfg),
                )
            else:
                raise ValueError(f"Unsupported integrator: {cfg.integrator}")

            mass = _get_block_mass(poisson)

            def l2_norm(x: np.ndarray) -> float:
                mx = np.einsum("kij,jk->ik", mass, x)
                return float(np.sqrt(np.sum(x * mx)))

            u_exact = sol_fn(mesh_ops.xyz, cfg.t_end, cfg.freq, cfg.alpha)
            l2_err_table[i, j] = l2_norm(uh - u_exact) / l2_norm(u_exact)

    print("Relative L2 error table:")
    print(l2_err_table)
    convergence = comp_convergence(l2_err_table, hs)
    print("Estimated convergence rates:")
    print(convergence)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dim", type=int, default=2, choices=[2, 3])
    parser.add_argument("--deg", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--dt", type=float, default=1e-4)
    parser.add_argument("--t-end", type=float, default=1e-3)
    parser.add_argument("--integrator", type=str, default="theta", choices=["theta", "ssp3"])
    parser.add_argument("--theta", type=float, default=0.5)
    args = parser.parse_args()

    cfg = HeatConfig(
        dim=args.dim,
        degs=tuple(args.deg),
        dt=args.dt,
        t_end=args.t_end,
        integrator=args.integrator,
        theta=args.theta,
        freq=1.0 if args.dim == 3 else 4.0,
    )
    main_convergence(cfg)


if __name__ == "__main__":
    main()