from pyndg.mesh import read_mesh
from pyndg.ops.meshops import MeshOps
from pyndg.mesh.bc import BC
from pyndg.physics.poisson import Poisson
from pyndg.utils.plot import plot_2d
from pyndg.mesh.generate import generate_rectangular_mesh, generate_box_mesh
from pyndg.mesh import Mesh

from pathlib import Path
import numpy as np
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


def bc_fn(xyz, nxyz, maps):
    bc_eval = np.zeros(xyz.shape[1:])
    for bc in maps.values():
        bc_eval.flat[bc] = sol_fn(xyz.reshape(xyz.shape[0], -1)[:, bc])
    return bc_eval



def main():

    degs = [1]
    meshes = [Mesh(*generate_box_mesh(1.0, 1.0, 1.0, n)) for n in [4]]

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


if __name__ == "__main__":
    main()
