from pyndg.mesh import read_mesh
from pyndg.ops.meshops import MeshOps
from pyndg.mesh.bc import BC
from pyndg.physics.poisson import Poisson
from pyndg.utils.plot import plot_2d
from pyndg.mesh.generate import generate_rectangular_mesh, generate_box_mesh
from pyndg.mesh import Mesh

from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import scipy.sparse
import argparse

np.set_printoptions(threshold=np.inf)
np.set_printoptions(linewidth=np.inf)

freq = 4.0


def sol_fn(xyz):
    return np.prod(np.sin(freq * np.pi * xyz), axis=0)


def rhs_fn(xyz):
    return xyz.shape[0] * freq * freq * np.pi * np.pi * sol_fn(xyz)

#@jax.jit
def bc_fn(xyz, nxyz, maps):
    bc_eval = jnp.zeros(xyz.shape[1:])
    for bc in maps.values():
        vals = sol_fn(xyz.reshape(xyz.shape[0], -1)[:, bc])
        bc_eval = bc_eval.ravel().at[bc].set(vals).reshape(bc_eval.shape)
    return bc_eval


def main_circle():
    N = 5

    home_path = Path(__file__).resolve().parent.parent
    mesh_path = home_path / "mesh" / "gambit" / "circA01.neu"

    mesh = read_mesh(mesh_path)
    mesh.face_tag = np.where(mesh.face_tag == 15, 1, mesh.face_tag)
    mesh_ops = MeshOps(mesh, N)
    params = {"penalty": 20.0, "bc_tags": {1: BC.Dirichlet}}
    problem = Poisson(mesh_ops, params)

    problem.assemble()
    rhs = problem.assemble_rhs(rhs_fn, bc_fn)
    uh = scipy.sparse.linalg.spsolve(problem.stiff_mat, rhs.flatten(order="F"))
    uh = uh.reshape(mesh_ops.Np, mesh_ops.K, order="F")

    plot_2d(mesh_ops, uh)
    plt.show()


def comp_convergence(table, hs):
    table = np.asarray(table, dtype=float)
    hs = np.asarray(hs, dtype=float)

    if table.ndim == 1:
        table = table[:, None]

    err_ratios = table[:-1, :] / table[1:, :]
    h_ratios = (hs[:-1] / hs[1:])[:, None]

    return np.log(err_ratios) / np.log(h_ratios)


def main_convergence(dim):
    assert dim in [2, 3]

    if dim == 2:
        degs = [1, 2, 3, 4, 5]
        nref = 4
        e2v, vxy, _ = generate_rectangular_mesh(1.0, 1.0, n=4, structured=True)
        meshes = [Mesh(vxy, e2v)]
        for _ in range(nref):
            meshes.append(meshes[-1].refine())
    else:
        global freq
        freq = 1.0
        degs = [1, 2, 3, 4]
        meshes = [Mesh(*generate_box_mesh(1.0, 1.0, 1.0, n)) for n in [4, 6, 8, 10]]

    params = {"penalty": 20.0, "bc_tags": {1: BC.Dirichlet}}

    l2_err_table = np.empty((len(meshes), len(degs)))
    hs = [mesh.inradius.max() for mesh in meshes]

    for i, mesh in enumerate(meshes):
        for j, deg in enumerate(degs):
            print(f"N={deg} h={hs[i]:.2e}")

            mesh_ops = MeshOps(mesh, deg)

            problem = Poisson(mesh_ops, params)
            print("Assembling...")
            problem.assemble()
            rhs = problem.assemble_rhs(rhs_fn, bc_fn)
            print("Solving...")
            rhs_tmp = rhs.flatten(order="F")
            uh = scipy.sparse.linalg.spsolve(
                problem.stiff_mat, rhs_tmp, use_umfpack=True
            )
            uh = uh.reshape(mesh_ops.Np, mesh_ops.K, order="F")

            def l2_norm(x):
                return np.sqrt(np.sum((x.T @ problem.mass) * x.T))

            uex = sol_fn(mesh_ops.xyz)
            l2_err_table[i, j] = l2_norm(uh - uex) / l2_norm(uex)

    print(l2_err_table)
    convergence = comp_convergence(l2_err_table, hs)
    print(convergence)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dim")
    args = parser.parse_args()

    if args.dim == "3":
        main_convergence(dim=3)
    elif args.dim == "2":
        main_convergence(dim=2)
    else:
        main_circle()


if __name__ == "__main__":
    main()
