import jax
import jax.numpy as jnp
from jax import lax
import numpy as np
import scipy.sparse
from functools import partial

from pyndg.mesh.bc import BC
import pyndg.backend as bkd
from pyndg.ops.meshops import apply_bc_maps


@jax.jit
def _mass_kernel(mesh_data):
    def compute_element(j_val):
        return j_val * mesh_data.int_phiphi

    return jax.vmap(compute_element)(mesh_data.J)


@jax.jit
def _Dxyz_kernel(mesh_data):
    return jnp.einsum("rdk,rij->dkij", mesh_data.J_rst_xyz, mesh_data.Dphi)


@jax.jit
def _stiff_self_kernel(mesh_data, Dxyz):
    return jnp.einsum(
        "k,dkji,jm,dkml->kil", mesh_data.J, Dxyz, mesh_data.int_phiphi, Dxyz
    )


@partial(jax.jit, static_argnames=["Nfp"])
def _hinv_kernel(mesh_data, Nfp):
    fscale_by_cell = mesh_data.fscale[::Nfp, :]  # (Nf, K)
    fscale_neigh = fscale_by_cell[mesh_data.e2f, mesh_data.e2e]  # (K, Nf)
    return jnp.maximum(fscale_by_cell.T, fscale_neigh)


@partial(jax.jit, static_argnames=["Nfp"])
def _Dnormal_kernel(mesh_data, Dxyz, Nfp):
    # nxyz : (ndim, Nf*Nfp, K) — take first node of each face as the normal
    lnxyz = mesh_data.nxyz[:, ::Nfp, :]  # (ndim, Nf, K)
    return jnp.einsum("dfk,dkij->kfij", lnxyz, Dxyz)  # (K, Nf, Np, Np)


_COEFS = jnp.asarray(
    [
        # loc_ff  loc_row  loc_col  neigh_ff neigh_row neigh_col
        [0.5, -0.5, -0.5, -0.5, -0.5, 0.5],  # interior
        [1.0, -1.0, -1.0, +0.0, +0.0, 0.0],  # dirichlet
        [0.0, +0.0, +0.0, +0.0, +0.0, 0.0],  # neumann
    ],
    dtype=bkd.jnp_prec,
)


@partial(jax.jit, static_argnames=["Nf", "Np"])
def _coupling_assemble_kernel(mesh_data, Dn, stiff_self, gtau, cids, K, Nf, Np):
    def _assemble_elem_kernel(cid):
        stiff_loc = stiff_self[cid]
        stiff_neigh = jnp.zeros((Nf, Np, Np), dtype=bkd.jnp_prec)
        for lfid in range(Nf):
            ncid = mesh_data.e2e[cid, lfid]
            nlfid = mesh_data.e2f[cid, lfid]

            Fm1 = mesh_data.vmap_m[lfid, :, cid] // K
            Fm2 = mesh_data.vmap_p[lfid, :, cid] // K

            gamma = gtau[cid, lfid]

            mmE = mesh_data.sJ[lfid, 0, cid] * mesh_data.face_int_phiphi[lfid]
            Dn1_f = Dn[cid, lfid][Fm1, :]  # (Nfp, Np)
            Dn2_f = -Dn[ncid, nlfid][Fm2, :]  # (Nfp, Np)

            tag = mesh_data.face_tag[cid, lfid]
            coef = _COEFS[tag]

            Adn1 = mmE @ Dn1_f
            Dn1tA = Dn1_f.T @ mmE
            Adn2 = mmE @ Dn2_f

            stiff_loc = stiff_loc.at[Fm1[:, None], Fm1].add(coef[0] * gamma * mmE)
            stiff_loc = stiff_loc.at[Fm1, :].add(coef[1] * Adn1)
            stiff_loc = stiff_loc.at[:, Fm1].add(coef[2] * Dn1tA)

            stiff_neigh = stiff_neigh.at[lfid, Fm1[:, None], Fm2].add(
                coef[3] * gamma * mmE
            )
            stiff_neigh = stiff_neigh.at[lfid, Fm1, :].add(coef[4] * Adn2)
            # Does not preserve axis order under scatter/gather lowering.
            # Advanced-index dimensions get moved to the front.
            stiff_neigh = stiff_neigh.at[lfid, :, Fm2].add(coef[5] * Dn1tA.T)

        return stiff_loc, stiff_neigh

    assemble_fn = jax.jit(jax.vmap(_assemble_elem_kernel))
    stiff, stiff_coupling = assemble_fn(cids)
    return stiff, stiff_coupling


@jax.jit
def _flatten_blocks(mesh_data, stiff, stiff_coupling):
    idxs = mesh_data.eid2ef
    stiff = jnp.concatenate([stiff, stiff_coupling[idxs[0], idxs[1]]])
    return stiff


def block_assemble_kernel(mesh_data, penalty, dims):
    mass = _mass_kernel(mesh_data)
    Dxyz = _Dxyz_kernel(mesh_data)
    Dn = _Dnormal_kernel(mesh_data, Dxyz, dims.Nfp)
    hinv = _hinv_kernel(mesh_data, dims.Nfp)
    gtau = penalty * (dims.N + 1) * (dims.N + 1) * hinv
    stiff_self = _stiff_self_kernel(mesh_data, Dxyz)
    stiff, stiff_coupling = _coupling_assemble_kernel(
        mesh_data, Dn, stiff_self, gtau, jnp.arange(dims.K), dims.K, dims.Nf, dims.Np
    )
    stiff = _flatten_blocks(mesh_data, stiff, stiff_coupling)
    return mass, stiff


@jax.jit
def _stiff_self_kernel_v2(mesh_data):
    # reference stiffness matrices, (dim, dim, Np, Np)
    S = jnp.einsum(
        "aji,jm,bml->abil", mesh_data.Dphi, mesh_data.int_phiphi, mesh_data.Dphi
    )
    # geometric factors, (K, dim, dim)
    G = jnp.einsum(
        "k,adk,bdk->kab", mesh_data.J, mesh_data.J_rst_xyz, mesh_data.J_rst_xyz
    )
    return jnp.einsum("kab,abil->kil", G, S)


def block_assemble_kernel_v2(mesh_data, penalty, dims):
    mass = _mass_kernel(mesh_data)
    Dxyz = _Dxyz_kernel(mesh_data)
    Dn = _Dnormal_kernel(mesh_data, Dxyz, dims.Nfp)
    hinv = _hinv_kernel(mesh_data, dims.Nfp)
    gtau = penalty * (dims.N + 1) * (dims.N + 1) * hinv
    stiff_self = _stiff_self_kernel_v2(mesh_data)
    stiff, stiff_coupling = _coupling_assemble_kernel(
        mesh_data, Dn, stiff_self, gtau, jnp.arange(dims.K), dims.K, dims.Nf, dims.Np
    )
    stiff = _flatten_blocks(mesh_data, stiff, stiff_coupling)
    return mass, stiff


# Hypothesis: the .at[].add scatters and intermediate (Np, Np)
# operators are now the main cost. This version replaces them
# with reference tables built once per mesh. It reuses
# _mass_kernel, _stiff_self_kernel_v1, _hinv_kernel and _flatten_blocks


def make_face_tables(mesh_data, dims):
    """Host-side, run once per mesh."""
    K, Nf, Np, Nfp = dims.K, dims.Nf, dims.Np, dims.Nfp
    Dphi = np.asarray(mesh_data.Dphi)
    Mf = np.asarray(mesh_data.face_int_phiphi)
    fm = np.asarray(mesh_data.vmap_m) // K  # (Nf, Nfp, K)
    assert (fm == fm[:, :, :1]).all(), "vmap_m // K depends on the cell"
    fm = fm[:, :, 0]
    fp = np.moveaxis(np.asarray(mesh_data.vmap_p) // K, 2, 0)  # (K, Nf, Nfp)

    # face type = (local face, neighbor node ordering)
    key = np.concatenate(
        [np.tile(np.arange(Nf), K)[:, None], fp.reshape(K * Nf, Nfp)], axis=1
    )
    types, tid = np.unique(key, axis=0, return_inverse=True)
    f_t = types[:, 0]

    R = np.eye(Np)[fm]  # (Nf, Nfp, Np)
    Rn = np.eye(Np)[types[:, 1:]]  # (nt, Nfp, Np)
    tables = dict(
        E=np.einsum("fip,fij,fjq->fpq", R, Mf, R),
        T=np.einsum("fip,fij,afjq->fapq", R, Mf, Dphi[:, fm, :]),
        P=np.einsum("tip,tij,tjq->tpq", R[f_t], Mf[f_t], Rn),
        Q=np.einsum("tip,tij,atjq->tapq", R[f_t], Mf[f_t], Dphi[:, types[:, 1:], :]),
        W=np.einsum("atip,tij,tjq->tapq", Dphi[:, fm[f_t], :], Mf[f_t], Rn),
    )
    dtype = mesh_data.J.dtype
    tables = {k: jnp.asarray(v, dtype) for k, v in tables.items()}
    tables["tid"] = jnp.asarray(tid.reshape(K, Nf))
    return tables


@jax.jit
def _face_kernel_tables(mesh_data, tables, stiff_self, gtau):
    Nfp = mesh_data.vmap_m.shape[1]
    nxyz = mesh_data.nxyz[:, ::Nfp, :]
    w = jnp.einsum("dfk,adk->kfa", nxyz, mesh_data.J_rst_xyz)
    s = mesh_data.sJ[:, 0, :].T  # (K, Nf)
    interior = mesh_data.face_tag == 0
    dirichlet = mesh_data.face_tag == 1

    # diagonal blocks
    c_pen = (0.5 * interior + 1.0 * dirichlet) * gtau * s
    c_con = -(0.5 * interior + 1.0 * dirichlet) * s
    B = jnp.einsum("kfa,faij->kij", c_con[..., None] * w, tables["T"])
    diag = stiff_self + jnp.einsum("kf,fij->kij", c_pen, tables["E"])
    diag = diag + B + jnp.swapaxes(B, 1, 2)

    # neighbor blocks (zero on boundary faces)
    half = 0.5 * interior * s
    wn = -w[mesh_data.e2e, mesh_data.e2f]

    def one(t, pen, con, sym):
        return (
            pen * tables["P"][t]
            + jnp.einsum("a,aij->ij", con, tables["Q"][t])
            + jnp.einsum("a,aij->ij", sym, tables["W"][t])
        )

    neigh = jax.vmap(jax.vmap(one))(
        tables["tid"], -half * gtau, -half[..., None] * wn, half[..., None] * w
    )
    return diag, neigh


def block_assemble_kernel_v3(mesh_data, penalty, dims):
    tables = make_face_tables(mesh_data, dims)
    mass = _mass_kernel(mesh_data)
    hinv = _hinv_kernel(mesh_data, dims.Nfp)
    gtau = penalty * (dims.N + 1) * (dims.N + 1) * hinv
    stiff_self = _stiff_self_kernel_v2(mesh_data)
    diag, neigh = _face_kernel_tables(mesh_data, tables, stiff_self, gtau)
    stiff = _flatten_blocks(mesh_data, diag, neigh)
    return mass, stiff


# Hypothesis: gathering (Np, Np) tables for every face
# is now a significant cost. This version sorts the faces
# by type and does one matrix product per type, and it
# computes only the interior faces.


@jax.jit
def _diag_kernel(mesh_data, tables, stiff_self, gtau):
    Nfp = mesh_data.vmap_m.shape[1]
    w = jnp.einsum("dfk,adk->kfa", mesh_data.nxyz[:, ::Nfp, :], mesh_data.J_rst_xyz)
    s = mesh_data.sJ[:, 0, :].T  # (K, Nf)
    interior = mesh_data.face_tag == 0
    dirichlet = mesh_data.face_tag == 1

    factor = (0.5 * interior + 1.0 * dirichlet) * s
    B = jnp.einsum("kfa,faij->kij", -factor[..., None] * w, tables["T"])
    diag = stiff_self + jnp.einsum("kf,fij->kij", factor * gtau, tables["E"])
    return diag + B + jnp.swapaxes(B, 1, 2), w, s


def make_grouped_kernel(mesh_data, tables):
    """Host-side, run once per mesh."""
    idx = np.asarray(mesh_data.eid2ef)  # (2, n_blocks): cell, face
    Nf = mesh_data.e2e.shape[1]
    t = np.asarray(tables["tid"])[idx[0], idx[1]]
    order = np.argsort(t, kind="stable")
    ids, counts = np.unique(t, return_counts=True)
    groups = [(int(i), int(n)) for i, n in zip(ids, counts)]
    cells, faces = jnp.asarray(idx[0][order]), jnp.asarray(idx[1][order])
    inverse = jnp.asarray(np.argsort(order))

    @jax.jit
    def neighbor_kernel(mesh_data, tables, w, s, gtau):
        ncells = mesh_data.e2e[cells, faces]
        nfaces = mesh_data.e2f[cells, faces]
        half = 0.5 * s[cells, faces][:, None]
        coef = jnp.concatenate(
            [
                -half * gtau[cells, faces][:, None],
                half * w[ncells, nfaces],
                half * w[cells, faces],
            ],
            axis=1,
        )  # (n_blocks, 1 + 2*dim)
        basis = jnp.concatenate(
            [tables["P"][:, None], tables["Q"], tables["W"]], axis=1
        )
        Np = basis.shape[-1]

        out, start = [], 0
        for tt, n in groups:
            flat = coef[start : start + n] @ basis[tt].reshape(basis.shape[1], -1)
            out.append(flat.reshape(n, Np, Np))
            start += n
        return jnp.concatenate(out)[inverse]

    def kernel(mesh_data, penalty, dims):
        mass = _mass_kernel(mesh_data)
        hinv = _hinv_kernel(mesh_data, dims.Nfp)
        gtau = penalty * (dims.N + 1) * (dims.N + 1) * hinv
        stiff_self = _stiff_self_kernel_v2(mesh_data)
        diag, w, s = _diag_kernel(mesh_data, tables, stiff_self, gtau)
        neigh = neighbor_kernel(mesh_data, tables, w, s, gtau)
        return mass, jnp.concatenate([diag, neigh])

    return kernel


_V4_CACHE = {}


def block_assemble_kernel_v4(mesh_data, penalty, dims):
    key = id(mesh_data)
    if key not in _V4_CACHE:
        tables = make_face_tables(mesh_data, dims)
        kernel = make_grouped_kernel(mesh_data, tables)
        # storing mesh_data keeps it alive, so its id cannot be reused
        _V4_CACHE[key] = (mesh_data, tables, kernel)

    _, tables, kernel = _V4_CACHE[key]
    return kernel(mesh_data, penalty, dims)


class Poisson:
    def __init__(self, mesh_ops, params):
        self.mesh_ops = mesh_ops
        self.params = params

        self.is_block_assembled = False
        self.is_assembled_rhs = False
        self.is_assembled = False
        self.is_ij_assembled = False

        self.tau = params["penalty"]
        self.bc_tags_map = params["bc_tags"]
        self.bc_type_map = apply_bc_maps(mesh_ops, self.bc_tags_map)

    def _assemble_ij(self):
        if self.is_ij_assembled:
            return
        connectivity_edges = self.mesh_ops.mesh.connectivity_edges
        self.ij = np.vstack(
            [
                np.stack([np.arange(self.mesh_ops.K)] * 2, axis=1),
                connectivity_edges,
                connectivity_edges[:, ::-1],
            ]
        )
        self.is_ij_assembled = True

    def _block_assemble(self):
        if self.is_block_assembled:
            return

        N = self.mesh_ops.N
        Np = self.mesh_ops.Np
        K = self.mesh_ops.K
        Nfp = self.mesh_ops.Nfp
        dim = self.mesh_ops.dim
        n_couples = self.mesh_ops.mesh.connectivity_edges.shape[0]

        ops = self.mesh_ops
        ref_ops = ops.ref_elem_ops
        mesh = ops.mesh

        self.stiff = np.zeros((K + n_couples * 2, Np, Np))
        self.mass = np.zeros((K, Np, Np))

        for cid in range(K):  # cid = cell id
            # global mass
            self.mass[cid] = ops.J[cid] * ref_ops.int_phiphi

            # global stiff
            Jmat = ops.J_rst_xyz[:, :, cid]
            Dxyz = [0] * dim
            for d1 in range(dim):
                for d2 in range(dim):
                    Dxyz[d1] += Jmat[d2, d1] * ref_ops.Dphi[d2]

            self.stiff[cid] = ops.J[cid] * sum(
                [Dxyz[d].T @ ref_ops.int_phiphi @ Dxyz[d] for d in range(dim)]
            )

            # face loop
            for lfid in range(dim + 1):  # lfid = local face id
                ncid = mesh.e2e[cid, lfid]  # neigh cell id
                nlfid = mesh.e2f[cid, lfid]  # neigh local face id

                Fm1 = ops.vmap_m[lfid, :, cid] // K
                Fm2 = ops.vmap_p[lfid, :, cid] // K

                ln = ops.nxyz[:, lfid * Nfp, cid]
                lsJ = ops.sJ[lfid, 0, cid]

                hinv = ops.fscale[[lfid, nlfid], 0, [cid, ncid]].max()

                # Penalty parameter
                gtau = self.tau * (N + 1) * (N + 1) * hinv
                # Scaled face mass matrix
                mmE = np.zeros((Np, Np))
                idx = np.ix_(ref_ops.fmasks[lfid], ref_ops.fmasks[lfid])
                mmE[idx] = lsJ * ref_ops.face_int_phiphi[lfid]
                # Derivative operators
                Dn1 = sum([ln[d] * Dxyz[d] for d in range(dim)])

                bc_type = self.bc_tags_map[mesh.face_tag[cid, lfid]]

                match bc_type:
                    case BC.Dirichlet:
                        # Dirichlet: full penalty on diagonal block
                        self.stiff[cid] += gtau * mmE - mmE @ Dn1 - Dn1.T @ mmE
                    case BC.Neumann:
                        # no flux
                        pass
                    case BC.NONE:
                        # Interior face: half contributions to diagonal block
                        self.stiff[cid] += 0.5 * (gtau * mmE - mmE @ Dn1 - Dn1.T @ mmE)

                        Jmat = ops.J_rst_xyz[:, :, ncid]
                        Dxyz2 = [0] * dim
                        for d1 in range(dim):
                            for d2 in range(dim):
                                Dxyz2[d1] += Jmat[d2, d1] * ref_ops.Dphi[d2]
                        Dn2 = sum([ln[d] * Dxyz2[d] for d in range(dim)])

                        # coupling term
                        loc_stiff = np.zeros((Np, Np))
                        loc_stiff[:, Fm2] += -0.5 * gtau * mmE[:, Fm1]
                        loc_stiff[Fm1, :] += -0.5 * mmE[np.ix_(Fm1, Fm1)] @ Dn2[Fm2, :]
                        loc_stiff[:, Fm2] += 0.5 * (Dn1.T @ mmE[:, Fm1])

                        couple_id = mesh.get_cell_couple_id(cid, ncid)
                        self.stiff[couple_id + K] = loc_stiff
                    case _:
                        raise NotImplementedError(f"Cannot handle BC {bc_type}")

        self._assemble_ij()
        self.is_block_assembled = True

    @staticmethod
    def _get_block_idxs(Np, cell_id1, cell_id2=None):
        if cell_id2 is None:
            cell_id2 = cell_id1

        row_indices = np.arange(cell_id1 * Np, (cell_id1 + 1) * Np, dtype=np.int32)
        col_indices = np.arange(cell_id2 * Np, (cell_id2 + 1) * Np, dtype=np.int32)
        rows_grid, cols_grid = np.meshgrid(row_indices, col_indices, indexing="ij")
        return rows_grid.flatten(), cols_grid.flatten()

    @staticmethod
    def assemble_stiff_from_blocks(mesh, stiff_blocks):
        K = mesh.K
        Np = stiff_blocks[0].shape[0]
        n = K * Np

        # stiffness
        connectivity_edges = mesh.connectivity_edges
        ii12, jj12 = zip(
            *(Poisson._get_block_idxs(Np, k1, k2) for k1, k2 in connectivity_edges)
        )
        ii21, jj21 = zip(
            *(Poisson._get_block_idxs(Np, k2, k1) for k1, k2 in connectivity_edges)
        )
        ii, jj = zip(*(Poisson._get_block_idxs(Np, k) for k in range(K)))
        ii = np.concatenate([np.concatenate(ii), *ii12, *ii21])
        jj = np.concatenate([np.concatenate(jj), *jj12, *jj21])
        stiff_mat = scipy.sparse.coo_matrix(
            (stiff_blocks.flat, (ii, jj)), shape=(n, n)
        ).tocsr()
        return stiff_mat

    def assemble(self):
        self._block_assemble()
        if self.is_assembled:
            return

        K = self.mesh_ops.K
        Np = self.mesh_ops.Np
        # mass
        ii, jj = zip(*(self._get_block_idxs(Np, k) for k in range(K)))
        ii = np.concatenate(ii)
        jj = np.concatenate(jj)
        n = K * self.mesh_ops.Np
        self.mass_mat = scipy.sparse.coo_matrix(
            (self.mass.flat, (ii, jj)), shape=(n, n)
        )

        # stiffness
        self.stiff_mat = self.assemble_stiff_from_blocks(self.mesh_ops.mesh, self.stiff)

        self.is_assembled = True

    def assemble_rhs(self, rhs_fn, bc_fn, force_assemble=False):
        if self.is_assembled_rhs and (not force_assemble):
            return self.rhs

        ops = self.mesh_ops
        ref_ops = ops.ref_elem_ops
        mesh = ops.mesh

        Np = ops.Np
        Nfp = ops.Nfp
        K = mesh.K
        N = ops.N
        Nf = ops.Nf
        dim = ops.dim

        self.rhs = np.zeros((Np, K))
        bc_maps = {
            int(tag): np.where(map.flatten())[0] for tag, map in ops.bc_maps.items()
        }
        bc_eval = bc_fn(ops.fxyz, ops.nxyz, bc_maps)

        map_d = self.bc_type_map[BC.Dirichlet]
        self.u_dir = np.zeros((Nfp * Nf, K), dtype=ops.xyz.dtype)
        self.u_dir[map_d] = bc_eval[map_d]
        self.u_dir = self.u_dir.reshape(ops.Nf, Nfp, K)

        map_n = self.bc_type_map[BC.Neumann]
        self.u_neu = np.zeros((Nfp * Nf, K), dtype=ops.xyz.dtype)
        self.u_neu[map_n] = bc_eval[map_n]
        self.u_neu = self.u_neu.reshape(ops.Nf, Nfp, K)

        for cid in range(K):
            Jmat = ops.J_rst_xyz[:, :, cid]
            Dxyz = [0] * dim
            for d1 in range(dim):
                for d2 in range(dim):
                    Dxyz[d1] += Jmat[d2, d1] * ref_ops.Dphi[d2]
            for lfid in range(Nf):
                Fm1 = ops.vmap_m[lfid, :, cid] // K
                ln = ops.nxyz[:, lfid * Nfp, cid]
                lsJ = ops.sJ[lfid, 0, cid]
                hinv = ops.fscale[lfid, 0, cid]

                # Penalty parameter
                gtau = self.tau * (N + 1) * (N + 1) * hinv
                # Scaled face mass matrix
                mmE = np.zeros((Np, Np))
                idx = np.ix_(ref_ops.fmasks[lfid], ref_ops.fmasks[lfid])
                mmE[idx] = lsJ * ref_ops.face_int_phiphi[lfid]
                # Derivative operators
                Dn1 = sum([ln[d] * Dxyz[d] for d in range(dim)])

                bc_type = self.bc_tags_map[mesh.face_tag[cid, lfid]]
                match bc_type:
                    case BC.Dirichlet:
                        self.rhs[:, cid] += (
                            gtau * mmE[:, Fm1] - Dn1.T @ mmE[:, Fm1]
                        ) @ self.u_dir[lfid, :, cid]
                    case BC.Neumann:
                        self.rhs[:, cid] += mmE[:, Fm1] @ self.u_neu[lfid, :, cid]
                    case BC.NONE:
                        pass
                    case _:
                        raise NotImplementedError(f"Cannot handle BC {bc_type}")

        rhs_vol = ref_ops.int_phiphi @ (rhs_fn(ops.xyz) * ops.J[None, :])
        self.rhs += rhs_vol

        self.is_assembled_rhs = True
        return self.rhs

    def matvec(self, x):
        self._block_assemble()
        assert self.ij.shape[0] == self.stiff.shape[0]
        Np = self.mesh.Np
        y = np.zeros_like(x)
        for k in range(self.stiff.shape[0]):
            i, j = self.ij[k, :]
            y[i * Np : (i + 1) * Np] += self.stiff[k] @ x[j * Np : (j + 1) * Np]
        return y


@partial(jax.jit, static_argnames=["Np"])
def matvec_vmap(x, ij, stiff, Np):
    row_indices, col_indices = ij[:, 0], ij[:, 1]
    x_reshaped = x.reshape(-1, Np)
    contributions = jax.vmap(lambda m, v: m @ v)(stiff, x_reshaped[col_indices])
    y_reshaped = jnp.zeros_like(x_reshaped).at[row_indices].add(contributions)
    return y_reshaped.flatten()


@partial(jax.jit, static_argnames=["Np"])
def matvec_segment(x, ij, stiff, Np):
    row_indices, col_indices = ij[:, 0], ij[:, 1]
    x_reshaped = x.reshape(-1, Np)
    contributions = jax.vmap(lambda m, v: m @ v)(stiff, x_reshaped[col_indices])
    y_reshaped = jax.ops.segment_sum(
        contributions, row_indices, num_segments=x_reshaped.shape[0]
    )
    return y_reshaped.flatten()


@partial(jax.jit, static_argnames=["Np"])
def matvec_fori(x, ij, stiff, Np):
    x_reshaped = x.reshape(-1, Np)
    y_init = jnp.zeros_like(x_reshaped)

    def body_fun(k, y_acc):
        i, j = ij[k, 0], ij[k, 1]
        return y_acc.at[i].add(stiff[k] @ x_reshaped[j])

    y_final = lax.fori_loop(0, stiff.shape[0], body_fun, y_init)
    return y_final.flatten()


@jax.jit
def to_cell_blocks(mesh_data, stiff):
    """Run once after assembly."""
    K, Nf = mesh_data.e2e.shape
    Np = stiff.shape[-1]
    idx = mesh_data.eid2ef
    neigh = jnp.zeros((K, Nf, Np, Np), stiff.dtype)
    neigh = neigh.at[idx[0], idx[1]].set(stiff[K:])
    return stiff[:K], neigh


# m1: no scatter, two contractions
@jax.jit
def matvec_cells(x, diag, neigh, e2e):
    u = x.reshape(diag.shape[0], -1)
    y = jnp.einsum("kij,kj->ki", diag, u)
    y = y + jnp.einsum("kfij,kfj->ki", neigh, u[e2e])
    return y.ravel()


@jax.jit
def to_row_blocks(diag, neigh):
    """Run once: (K, Np, (Nf+1)*Np)."""
    A = jnp.concatenate([diag[:, None], neigh], axis=1)
    return A.transpose(0, 2, 1, 3).reshape(diag.shape[0], diag.shape[1], -1)


# m2: one matrix-vector product per cell
@jax.jit
def matvec_rows(x, A, cols):
    u = x.reshape(A.shape[0], -1)
    return jnp.einsum("kij,kj->ki", A, u[cols].reshape(A.shape[0], -1)).ravel()


def make_matfree(mesh_data, penalty, dims):
    """Run once per mesh and penalty."""
    K, Nf, Np, Nfp = dims.K, dims.Nf, dims.Np, dims.Nfp
    fm = np.asarray(mesh_data.vmap_m)[:, :, 0] // K  # (Nf, Nfp)
    fp = np.moveaxis(np.asarray(mesh_data.vmap_p) // K, 2, 0)  # (K, Nf, Nfp)
    n, g = np.asarray(mesh_data.e2e), np.asarray(mesh_data.e2f)
    tag = np.asarray(mesh_data.face_tag)

    # position of each neighbor node within the neighbor's face
    pos = np.full((Nf, Np), -1)
    pos[np.arange(Nf)[:, None], fm] = np.arange(Nfp)
    j = pos[g[:, :, None], fp]
    assert (j[tag == 0] >= 0).all(), "face nodes do not match"
    mapP = (n * Nf + g)[:, :, None] * Nfp + np.maximum(j, 0)

    Mf = np.asarray(mesh_data.face_int_phiphi)
    L = np.einsum("fij,fin->fjn", Mf, np.eye(Np)[fm]).reshape(Nf * Nfp, Np)

    Jr = mesh_data.J_rst_xyz
    w = jnp.einsum("dfk,adk->kfa", mesh_data.nxyz[:, ::Nfp, :], Jr)
    s = mesh_data.sJ[:, 0, :].T
    half = 0.5 * (mesh_data.face_tag == 0) * s
    factor = half + (mesh_data.face_tag == 1) * s
    gtau = penalty * (dims.N + 1) ** 2 * _hinv_kernel(mesh_data, Nfp)

    return dict(
        G=jnp.einsum("k,adk,bdk->kab", mesh_data.J, Jr, Jr),
        D=mesh_data.Dphi,
        M=mesh_data.int_phiphi,
        L=jnp.asarray(L, w.dtype),
        w=w,
        factor=factor[..., None],
        half=half[..., None],
        gtau=gtau[..., None],
        fm=jnp.asarray(fm),
        fp=jnp.asarray(fp),
        nb=mesh_data.e2e[..., None],
        mapP=jnp.asarray(mapP),
    )


@jax.jit
def matvec_free(x, d):
    K, Np = d["G"].shape[0], d["M"].shape[0]
    u = x.reshape(K, Np)
    du = jnp.einsum("aij,kj->aki", d["D"], u)

    # face traces: own (M) and neighbor (N)
    uM = u[:, d["fm"]]
    uN = u[d["nb"], d["fp"]]
    dnM = jnp.einsum("kfa,akfi->kfi", d["w"], du[:, :, d["fm"]])
    dnN = dnM.ravel()[d["mapP"]]

    jump = d["factor"] * uM - d["half"] * uN
    lift = d["gtau"] * jump - d["factor"] * dnM + d["half"] * dnN
    y = lift.reshape(K, -1) @ d["L"]

    flux = jnp.einsum("kab,bkn->akn", d["G"], du)
    for a in range(d["D"].shape[0]):
        t = (-d["w"][:, :, a, None] * jump).reshape(K, -1) @ d["L"]
        y = y + (flux[a] @ d["M"] + t) @ d["D"][a]
    return y.ravel()
