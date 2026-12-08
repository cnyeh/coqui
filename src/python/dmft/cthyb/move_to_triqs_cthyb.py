"""
==========================================================================
CoQuí: Correlated Quantum ínterface

Copyright (c) 2022-2026 Simons Foundation & The CoQuí developer team

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==========================================================================
"""
r"""
Code of the CT-HYB backend whose place is the TRIQS/cthyb library, written as it would stand
there: it imports only the library, TRIQS and NumPy, prints and logs nothing, and follows the
library's code style. The adapter calls ``solve_generic`` or ``solve_density``.

Functional interface, as ``triqs_cthyb.solve_generic`` and the post-processing of
``triqs_ctseg``; what is added to the library's ``solve_generic``:

``solve_generic``
    (1) ``D0_iw``, the retarded density-density interaction, written to ``D0_tau``; (2) the
    post-processing below in place of the library's strategies (``postprocess`` is ``"dyson"``
    or a ``TailFitParams``); (3) ``symmetrize_func`` and ``degenerate_blk``; (4) the result
    carries ``Pi_iw``, ``W_iw`` and ``Chi_iw`` (``CthybResults``).
``solve_density``
    No counterpart in the library: the density matrix only.
``postprocess_sigma``
    Dyson self-energy from the measured ``G(tau)`` with a tail fit. Different from the
    library's tail-fit strategy in: (5) the known zeroth moment is the Hartree-Fock
    self-energy with the static Hartree field of ``D0``, which the library's ``Sigma_moments``
    lack; (6) the density-matrix elements between two symmetry sectors of ``h_loc``, absent
    from the measured density matrix, are taken from ``G(tau = beta)``; (7) ``G`` is recomputed
    from the fitted self-energy.
``postprocess_pi``
    No counterpart in the library: polarization and screened interaction from ``nn_tau``.
"""
from dataclasses import dataclass, asdict
from typing import Any

import numpy as np
from triqs.gfs import (Gf, BlockGf, MeshImFreq, MeshDLRImFreq, make_gf_dlr, make_gf_imfreq, make_gf_imtime,
                       fit_gf_dlr, make_hermitian, inverse, iOmega_n)
from triqs.gfs.tools import make_zero_tail
from triqs.solver_utils import SolverResults, tail_fit
from triqs_cthyb import Solver
from triqs_cthyb.util import orbital_occupations
from triqs_cthyb.solve_generic import TailFitParams, _canonicalize_h_loc0


@dataclass
class CthybResults(SolverResults):
    """``triqs.solver_utils.SolverResults`` with the two-particle results of the post-processing.

    Attributes
    ----------
    Pi_iw : Gf, optional
        Density-density polarization, spin-summed, on the bosonic DLR mesh.
    W_iw : Gf, optional
        Screened interaction without the bare interaction, on the same mesh.
    Chi_iw : Gf, optional
        Connected density-density correlator, spin-summed, on the same mesh.
    """
    Pi_iw: Any | None = None
    W_iw: Any | None = None
    Chi_iw: Any | None = None


def block_offsets(gf_struct):
    """The first colour of every block of ``gf_struct``, as a list of int."""
    return [int(x) for x in np.cumsum([0] + [R for _, R in gf_struct])[:-1]]


def connected_by_plateau(Q_tau, beta):
    """The correlator minus its plateau, the mean over tau in [beta/4, 3 beta/4] (leading axis tau).

    Returns
    -------
    connected, plateau : numpy.ndarray
    """
    n_tau = Q_tau.shape[0]
    plateau = np.asarray(Q_tau[n_tau // 4:n_tau - n_tau // 4]).mean(axis=0)
    return np.asarray(Q_tau) - plateau, plateau


def fit_tau_correlator(g_tau, dlr_wmax, dlr_eps):
    """DLR fit of a bosonic correlator on a uniform tau grid, with ``w_max = min(dlr_wmax, pi / (4 dtau))``.

    Returns
    -------
    g_dlr : Gf on MeshDLR
    w_max : float
        The cutoff used.
    """
    dtau = g_tau.mesh.beta / (len(g_tau.mesh) - 1)
    w_max = float(min(dlr_wmax, np.pi / (4.0 * dtau)))
    return fit_gf_dlr(g_tau, w_max=w_max, eps=dlr_eps, symmetrize=True), w_max


def _at_matsubara(g_dlr, indices, beta, statistic="Boson"):
    """A Gf on MeshDLR at the Matsubara indices ``indices``, as an array ``(len(indices),) + target_shape``."""
    indices = np.asarray(indices, dtype=int)
    iw_mesh = MeshImFreq(beta=beta, statistic=statistic, n_iw=int(np.abs(indices).max()) + 2)
    return np.array([np.asarray(g_dlr(iw_mesh(int(n)))) for n in indices])


def _component(g, i1, i2):
    """Entry ``[i1, i2]`` of a matrix-valued ``Gf`` as a ``(1, 1)`` ``Gf`` on the same mesh (a copy)."""
    out = Gf(mesh=g.mesh, target_shape=(1, 1))
    out.data[:, 0, 0] = g.data[:, i1, i2]
    return out


def resolve_tail_fit_window(tail_fit_params, beta, n_iw):
    """
    The tail-fit window as mesh indices for a uniform mesh of ``n_iw`` positive frequencies.

    The Hartree form is converted as ``triqs.solver_utils.tail_fit`` does,
    ``n = int(0.5 (w beta / pi - 1))``; explicit ``fit_min_n`` / ``fit_max_n`` win; without either form
    the window is ``[0.8 n_iw, n_iw)``. ``fit_max_n`` is
    clipped to ``n_iw`` (``tail_fit`` returns NaN beyond the mesh instead of clipping), and a window
    that starts at or beyond the mesh raises, before any solve.

    Parameters
    ----------
    tail_fit_params : dict
            ``fit_min_w``, ``fit_max_w``, ``fit_min_n``, ``fit_max_n``, ``fit_max_moment``.
    beta : float
    n_iw : int

    Returns
    -------
    dict
            ``fit_min_n``, ``fit_max_n`` (resolved), ``fit_max_moment``.

    Raises
    ------
    ValueError
            ``fit_min_n`` at or beyond ``n_iw``.
    """
    def to_n(w):
        return int(0.5 * (float(w) * beta / np.pi - 1.0))
    fit_min_n = tail_fit_params.get("fit_min_n")
    fit_max_n = tail_fit_params.get("fit_max_n")
    if fit_min_n is None:
        fit_min_n = to_n(tail_fit_params["fit_min_w"]) if tail_fit_params.get("fit_min_w") is not None else int(0.8 * n_iw)
    if fit_max_n is None:
        fit_max_n = to_n(tail_fit_params["fit_max_w"]) if tail_fit_params.get("fit_max_w") is not None else n_iw
    fit_min_n, fit_max_n = int(fit_min_n), min(int(fit_max_n), int(n_iw))
    if fit_min_n >= n_iw:
        raise ValueError(f"the tail-fit window starts at mesh index "
                                          f"{fit_min_n} (fit_min_w / fit_min_n) but the uniform mesh has n_iw = {n_iw}; lower "
                                          f"fit_min_w or raise n_iw")
    if fit_min_n >= fit_max_n:
        raise ValueError(f"empty tail-fit window, indices "
                                          f"[{fit_min_n}, {fit_max_n}) on a mesh of n_iw = {n_iw}")
    return {"fit_min_n": fit_min_n, "fit_max_n": fit_max_n, "fit_max_moment": tail_fit_params.get("fit_max_moment")}


def g_iw_from_g_tau(G_tau, gf_struct, n_iw, degenerate_blk=None, symmetrize_func=None):
    """
    The measured ``G(tau)`` on the uniform Matsubara mesh: Fourier transform with the known ``1/iw``
    moment, hermitized and averaged over the degenerate blocks.

    Parameters
    ----------
    G_tau : triqs.gfs.BlockGf
            The measured ``G(tau)``, a ``(d, d)`` matrix per block.
    gf_struct : list of (str, int)
    n_iw : int
            The uniform mesh.
    degenerate_blk : list of lists of int, optional
    symmetrize_func : callable, optional
        ``symmetrize_func(BlockGf, degenerate_blk)``.

    Returns
    -------
    triqs.gfs.BlockGf on ``MeshImFreq(n_iw)``
    """
    mesh = MeshImFreq(beta=G_tau.mesh.beta, statistic="Fermion", n_iw=n_iw)
    G_iw = BlockGf(mesh=mesh, gf_struct=gf_struct)
    for name, g in G_iw:
        km = make_zero_tail(g, 2)
        km[1] = np.eye(g.target_shape[0])
        g.set_from_fourier(G_tau[name], km)
    G_iw = make_hermitian(G_iw)
    if symmetrize_func is not None and degenerate_blk:
        G_iw = symmetrize_func(G_iw, degenerate_blk)
    return G_iw


def density_matrix_sector_mask(h_loc_diag, gf_struct):
    """
    Which elements ``<c+_a c_a'>`` of every block the solver's density matrix holds.

    cthyb measures the reduced density matrix sector by sector of the symmetry sectors of ``h_loc``
    (``triqs.atom_diag``), so it holds ``<c+_a c_a'>`` only when ``c+_a c_a'`` maps every sector onto
    itself; an element between two sectors, which Delta alone can make nonzero, comes out as zero
    whatever its value.

    Parameters
    ----------
    h_loc_diag : triqs.atom_diag.AtomDiag
            The solver's ``h_loc_diagonalization``.
    gf_struct : list of (str, int)

    Returns
    -------
    list of np.ndarray (d, d) of bool
            ``True`` where the density matrix holds the element.
    """
    linear = {(str(indices[0]), int(indices[1])): index for index, indices in enumerate(h_loc_diag.fops)}
    n_sub = int(h_loc_diag.n_subspaces)
    out = []
    for name, size in gf_struct:
        mask = np.ones((size, size), dtype=bool)
        for a in range(size):
            for b in range(size):
                la, lb = linear[(name, a)], linear[(name, b)]
                for sector in range(n_sub):
                    target = h_loc_diag.c_connection(lb, sector)
                    if target != -1 and h_loc_diag.cdag_connection(la, target) != sector:
                        mask[a, b] = False
                        break
        out.append(mask)
    return out


def density_from_g_tau(G_tau, gf_struct, dlr_wmax, dlr_eps):
    """
    The density matrix ``rho[a, a'] = <c+_a' c_a> = G(tau = 0-) = -G(beta)`` of every block from the
    measured ``G(tau)``: a DLR least-squares fit of the uniform-grid data (``fit_gf_dlr`` at the
    problem's ``dlr_wmax`` and ``dlr_eps``) evaluated at ``tau = beta``. The fit averages the noise
    of the grid, where the last grid point alone, or a tail fit of ``G(iw)``, does not.

    Parameters
    ----------
    G_tau : triqs.gfs.BlockGf
            The measured ``G(tau)``, a ``(d, d)`` matrix per block.
    gf_struct : list of (str, int)
    dlr_wmax, dlr_eps : float

    Returns
    -------
    list of np.ndarray (d, d), complex
    """
    out = []
    for name, _ in gf_struct:
        g_dlr = fit_gf_dlr(G_tau[name], w_max=float(dlr_wmax), eps=float(dlr_eps), symmetrize=True)
        out.append(-np.asarray(make_gf_imtime(g_dlr, 2).data[-1], dtype=complex))
    return out


def sigma_from_g_tau(G_tau, delta_iw, h0_blocks, sigma_infty_blocks, gf_struct, n_iw, degenerate_blk,
                     tail_fit_params, symmetrize_func=None):
    """
    ``sigma_from_g_iw`` of ``g_iw_from_g_tau(G_tau, gf_struct, n_iw, degenerate_blk)``.

    Returns
    -------
    Sigma_iw, G_iw, G0_iw : triqs.gfs.BlockGf on ``MeshImFreq(n_iw)``
    """
    G_iw = g_iw_from_g_tau(G_tau, gf_struct, n_iw, degenerate_blk, symmetrize_func)
    return sigma_from_g_iw(G_iw, delta_iw, h0_blocks, sigma_infty_blocks, gf_struct, tail_fit_params)


def sigma_from_g_iw(G_iw, delta_iw, h0_blocks, sigma_infty_blocks, gf_struct, tail_fit_params):
    """
    The Dyson self-energy on the uniform Matsubara mesh of ``G_iw``.

    ``G0 = (iw - h0 - Delta)^-1`` with the exact DLR ``Delta``, a matrix per block;
    ``Sigma = G0^-1 - G^-1``; with ``tail_fit_params`` the tail of ``Sigma`` is fitted
    (``triqs.solver_utils.tail_fit``) with ``sigma_infty_blocks`` as the known zeroth moment and ``G``
    is recomputed from the Dyson equation, so the two stay consistent.

    Parameters
    ----------
    G_iw : triqs.gfs.BlockGf on ``MeshImFreq``
            The measured ``G``, hermitized and symmetrized (``g_iw_from_g_tau``).
    delta_iw : triqs.gfs.BlockGf
            ``Delta(iw)`` on the fermionic DLR mesh.
    h0_blocks : list of array (d, d)
            The one-body matrix of every block (``mu_shift`` included).
    sigma_infty_blocks : list of array (d, d)
            The static self-energy of every block.
    gf_struct : list of (str, int)
    tail_fit_params : dict or None
            ``fit_min_n``, ``fit_max_n``, ``fit_min_w``, ``fit_max_w``, ``fit_max_moment``; resolved to
            mesh indices by ``resolve_tail_fit_window`` (clipped to the mesh).

    Returns
    -------
    Sigma_iw, G_iw, G0_iw : triqs.gfs.BlockGf on the mesh of ``G_iw``
            The full self-energy (static part included), ``G`` and ``G0``.
    """
    beta = G_iw.mesh.beta
    n_iw = len(G_iw.mesh) // 2
    G0_iw = G_iw.copy()
    for b, (name, g) in enumerate(G0_iw):
        delta_uni = make_gf_imfreq(make_gf_dlr(delta_iw[name]), n_iw)
        g << inverse(iOmega_n - np.asarray(h0_blocks[b]) - delta_uni)
    Sigma_iw = inverse(G0_iw) - inverse(G_iw)
    if tail_fit_params is not None:
        window = resolve_tail_fit_window(tail_fit_params, beta, n_iw)
        known = {name: np.asarray(sigma_infty_blocks[b], dtype=complex)[None]
                          for b, (name, _) in enumerate(gf_struct)}
        Sigma_iw = tail_fit(Sigma_iw, fit_min_n=window["fit_min_n"], fit_max_n=window["fit_max_n"],
                                                fit_max_moment=window["fit_max_moment"], fit_known_moments=known)
        G_iw = inverse(inverse(G0_iw) - Sigma_iw)
    return Sigma_iw, G_iw, G0_iw


def chi_from_q_tau(Q_tau, gf_struct, wn_b, beta, dlr_wmax, dlr_eps):
    """
    The plateau-connected colour correlator at the bosonic Matsubara integers ``wn_b`` from the
    measured ``<n_a(tau) n_b(0)>`` (``Block2Gf``, one ``(d1, d2)`` block per block pair on a uniform
    tau grid, equal-time part included: the fork's ``Q_tau`` or ``nn_tau``).

    Returns
    -------
    chi_c : np.ndarray (len(wn_b), n_color, n_color), real
    w_max_fit : float
            The DLR cutoff the fit used (``fit_tau_correlator``).
    """
    wn_b = np.asarray(wn_b, dtype=int)
    offs = block_offsets(gf_struct)
    n_color = sum(size for _, size in gf_struct)
    chi_c = np.zeros((len(wn_b), n_color, n_color))
    w_max_fit = dlr_wmax
    for b1, (n1, d1) in enumerate(gf_struct):
        for b2, (n2, d2) in enumerate(gf_struct):
            for i1 in range(d1):
                for i2 in range(d2):
                    q = _component(Q_tau[n1, n2], i1, i2)
                    conn, _ = connected_by_plateau(np.asarray(q.data).real, beta)
                    q.data[:] = conn
                    q_dlr, w_max_fit = fit_tau_correlator(q, dlr_wmax, dlr_eps)
                    chi_c[:, offs[b1] + i1, offs[b2] + i2] = _at_matsubara(q_dlr, wn_b // 2, beta)[:, 0, 0].real
    return chi_c, w_max_fit


def build_color_tables(gf_struct):
    """Block, index in the block, spin and orbital of every colour of ``gf_struct``.

    Colours are numbered in ``gf_struct`` order; the spin is 0 for a block name starting with
    ``"up"`` and 1 otherwise; the orbital counts the colours of one spin in order.
    """
    block, index_in_block, spin, orbital = [], [], [], []
    first = [0, 0]
    for n, (bl, R) in enumerate(gf_struct):
        s = 0 if bl.startswith("up") else 1
        for u in range(R):
            block.append(n)
            index_in_block.append(u)
            spin.append(s)
            orbital.append(first[s] + u)
        first[s] += R
    return np.array(block), np.array(index_in_block), np.array(spin), np.array(orbital)


def _symmetrize_color_matrix(M, degenerate_blk, block, index_in_block, spin, orbital):
    """Average the last two axes of a colour matrix over the equivalent pairs of colours.

    Within a group of degenerate blocks, two pairs are equivalent if they agree in: same spin or
    not, same orbital or not, same block or not, and the index of each colour in its block.
    """
    out = np.array(M, copy=True)
    for group in degenerate_blk or []:
        colors = [c for n in group for c in np.flatnonzero(block == int(n))]
        classes = {}
        for c1 in colors:
            for c2 in colors:
                key = (bool(spin[c1] == spin[c2]), bool(orbital[c1] == orbital[c2]),
                       bool(block[c1] == block[c2]), int(index_in_block[c1]), int(index_in_block[c2]))
                classes.setdefault(key, []).append((int(c1), int(c2)))
        for pairs in classes.values():
            avg = np.mean([out[..., c1, c2] for c1, c2 in pairs], axis=0)
            for c1, c2 in pairs:
                out[..., c1, c2] = avg
    return out


def _density_density_matrix(h_int, gf_struct):
    """Coefficients of the terms ``n_c1 n_c2`` of ``h_int`` as a symmetric colour matrix; other terms are left out."""
    offset = block_offsets(gf_struct)
    index = {bl: n for n, (bl, _) in enumerate(gf_struct)}
    n_color = sum(R for _, R in gf_struct)
    V = np.zeros((n_color, n_color))
    for term, coef in h_int:
        if len(term) != 4 or [dag for dag, _ in term] != [True, True, False, False]:
            continue
        i, j, k, l = [offset[index[bl]] + int(u) for _, (bl, u) in term]
        if i == l and j == k:            # cdag_i cdag_j c_j c_i = n_i n_j
            V[i, j] += np.real(coef)
            V[j, i] += np.real(coef)
        elif i == k and j == l:          # cdag_i cdag_j c_i c_j = -n_i n_j
            V[i, j] -= np.real(coef)
            V[j, i] -= np.real(coef)
    return V


def _D0_static(D0_iw, gf_struct):
    """``D0(i nu = 0)`` as a real colour matrix."""
    offset = block_offsets(gf_struct)
    n_color = sum(R for _, R in gf_struct)
    D = np.zeros((n_color, n_color))
    for n1, (bl1, R1) in enumerate(gf_struct):
        for n2, (bl2, R2) in enumerate(gf_struct):
            g = D0_iw[bl1, bl2]
            D[offset[n1]:offset[n1] + R1, offset[n2]:offset[n2] + R2] = \
                _at_matsubara(make_gf_dlr(g), [0], g.mesh.beta)[0].real
    return D


def density_matrix(solver, dlr_wmax=None, dlr_eps=None):
    """Density matrix of the solved problem, ``rho[a, b] = <cdag_b c_a>`` per block.

    Parameters
    ----------
    solver : triqs_cthyb.Solver
        After a solve with ``measure_density_matrix``.
    dlr_wmax, dlr_eps : float, optional
        If given, the elements between two symmetry sectors of ``h_loc``, which the measured
        density matrix does not hold, are taken from the DLR fit of the measured ``G(tau)`` at
        ``tau = beta``; ``G_tau`` must have been measured.

    Returns
    -------
    rho : list of numpy.ndarray
        One ``(R, R)`` complex matrix per block.
    missing : list of (str, int, int)
        Block and indices of the elements taken from ``G(tau)``.
    """
    gf_struct = solver.gf_struct
    occ = orbital_occupations(solver.density_matrix, gf_struct, solver.h_loc_diagonalization)
    # occ[a, b] = <cdag_a c_b>
    rho = [np.asarray(occ[bl], dtype=complex).T for bl, _ in gf_struct]
    missing = []
    if dlr_wmax is not None:
        held = density_matrix_sector_mask(solver.h_loc_diagonalization, gf_struct)
        missing = [(bl, int(a), int(b)) for n, (bl, _) in enumerate(gf_struct) for a, b in zip(*np.nonzero(~held[n]))]
        if missing:
            rho_g = density_from_g_tau(solver.G_tau, gf_struct, dlr_wmax, dlr_eps)
            for n in range(len(gf_struct)):
                rho[n][~held[n]] = rho_g[n][~held[n]]
    return rho, missing


def sigma_hartree_fock(rho, h_int, gf_struct, D0_iw=None):
    """Hartree-Fock self-energy from the density matrices.

    Parameters
    ----------
    rho : list of numpy.ndarray
        ``rho[a, b] = <cdag_b c_a>`` per block.
    h_int : Operator
        Terms ``coef * cdag_i cdag_j c_k c_l``.
    gf_struct : list of (str, int)
    D0_iw : Block2Gf, optional
        Retarded density-density interaction; its static Hartree field is added on the diagonal.

    Returns
    -------
    list of numpy.ndarray
        One ``(R, R)`` matrix per block.
    """
    index = {bl: n for n, (bl, _) in enumerate(gf_struct)}
    sigma = [np.zeros((R, R), dtype=complex) for _, R in gf_struct]

    def ev(x, y):                # <cdag_x c_y>
        return rho[x[0]][y[1], x[1]] if x[0] == y[0] else 0.0

    def add(x, y, value):        # coefficient of cdag_x c_y
        if x[0] == y[0]:
            sigma[x[0]][x[1], y[1]] += value

    for term, coef in h_int:
        if len(term) != 4 or [dag for dag, _ in term] != [True, True, False, False]:
            raise ValueError(f"h_int term {term} is not of the form cdag cdag c c")
        i, j, k, l = [(index[bl], int(u)) for _, (bl, u) in term]
        add(i, l, coef * ev(j, k))
        add(j, k, coef * ev(i, l))
        add(i, k, -coef * ev(j, l))
        add(j, l, -coef * ev(i, k))

    if D0_iw is not None:
        block, index_in_block, _, _ = build_color_tables(gf_struct)
        densities = np.concatenate([np.diag(r).real for r in rho])
        field = _D0_static(D0_iw, gf_struct) @ densities
        for c in range(len(densities)):
            sigma[block[c]][index_in_block[c], index_in_block[c]] += field[c]
    return sigma


def postprocess_sigma(solver, Delta_iw, h_loc0_bl, h_int, D0_iw=None, postprocess='dyson',
                      symmetrize_func=None, degenerate_blk=None):
    """Post-process the self-energy from the CT-HYB solver.

    Parameters
    ----------
    solver : triqs_cthyb.Solver
        After a solve with ``measure_G_tau`` and ``measure_density_matrix``.
    Delta_iw : BlockGf
        Hybridization function on a MeshDLRImFreq.
    h_loc0_bl : list of numpy.ndarray
        Local non-interacting Hamiltonian, one matrix per block.
    h_int : Operator
        The interaction of the solve.
    D0_iw : Block2Gf, optional
        Retarded density-density interaction.
    postprocess : str | TailFitParams
        ``'dyson'``, or the window of the tail fit of the Dyson self-energy.
    symmetrize_func : callable, optional
        ``symmetrize_func(obj, degenerate_blk)`` for a BlockGf and for a list of block
        matrices; applied only if ``degenerate_blk`` is given.
    degenerate_blk : list of lists of int, optional
        Groups of degenerate blocks.

    Returns
    -------
    dict
        ``G_iw``, ``Sigma_iw`` and ``Sigma_dynamic`` (BlockGf on the uniform Matsubara mesh of
        the solver), ``G_tau``, ``Sigma_HartreeFock`` (list of matrices) and ``density_matrix``
        (list of matrices, ``rho[a, b] = <cdag_b c_a>``).
    """
    gf_struct = solver.gf_struct
    mesh = Delta_iw.mesh
    rho, _ = density_matrix(solver, mesh.w_max, mesh.eps)
    Sigma_HartreeFock = sigma_hartree_fock(rho, h_int, gf_struct, D0_iw)
    if symmetrize_func is not None and degenerate_blk:
        Sigma_HartreeFock = list(symmetrize_func(Sigma_HartreeFock, degenerate_blk))

    if postprocess == 'dyson':
        tail_fit_params = None
    elif isinstance(postprocess, TailFitParams):
        tail_fit_params = asdict(postprocess)
    else:
        raise TypeError(f"Unknown postprocess type: {type(postprocess)}. Expected 'dyson' or TailFitParams")
    Sigma_iw, G_iw, _ = sigma_from_g_tau(solver.G_tau, Delta_iw, h_loc0_bl, Sigma_HartreeFock, gf_struct,
                                         solver.n_iw, degenerate_blk, tail_fit_params, symmetrize_func)

    Sigma_dynamic = Sigma_iw.copy()
    for n, (bl, g) in enumerate(Sigma_dynamic):
        g.data[:] -= np.asarray(Sigma_HartreeFock[n])[None]

    return {
        'G_iw': G_iw,
        'G_tau': solver.G_tau,
        'Sigma_iw': Sigma_iw,
        'Sigma_dynamic': Sigma_dynamic,
        'Sigma_HartreeFock': Sigma_HartreeFock,
        'density_matrix': rho,
    }


def pi_w_from_chi(chi, V, D, gf_struct, degenerate_blk=None):
    r"""Polarization and screened interaction from the connected density correlator.

    With :math:`U(\nu) = V + D(\nu)` between an orbital of spin up and one of spin down, and
    :math:`\chi` summed over the spins: :math:`\Pi = \chi\,[U\chi - 1]^{-1}` and
    :math:`W = U - U\chi U - V`, as matrices over the orbitals.

    Parameters
    ----------
    chi : numpy.ndarray, (n_w, n_color, n_color)
        Connected :math:`\langle n_{c_1} n_{c_2}\rangle(i\nu)`.
    V : numpy.ndarray, (n_color, n_color)
        Coefficients of the static density-density interaction.
    D : numpy.ndarray, (n_w, n_color, n_color)
        Retarded density-density interaction.
    gf_struct : list of (str, int)
    degenerate_blk : list of lists of int, optional
        Groups of degenerate blocks; ``chi`` is averaged over the equivalent pairs of colours.

    Returns
    -------
    Pi, W, Chi : numpy.ndarray, (n_w, n_orb, n_orb)
    """
    block, index_in_block, spin, orbital = build_color_tables(gf_struct)
    n_color = len(block)
    assert n_color % 2 == 0, "n_color is an odd number."
    n_orb = n_color // 2

    chi = 0.5 * (np.real(chi) + np.real(chi).transpose(0, 2, 1))
    chi = _symmetrize_color_matrix(chi, degenerate_blk, block, index_in_block, spin, orbital)
    Chi = np.zeros((chi.shape[0], n_orb, n_orb))
    for c1 in range(n_color):
        for c2 in range(n_color):
            Chi[:, orbital[c1], orbital[c2]] += chi[:, c1, c2]

    up = [int(np.flatnonzero((spin == 0) & (orbital == m))[0]) for m in range(n_orb)]
    dn = [int(np.flatnonzero((spin == 1) & (orbital == m))[0]) for m in range(n_orb)]
    V_dd = np.asarray(V)[np.ix_(up, dn)]
    U = V_dd[None] + np.asarray(D)[:, up, :][:, :, dn]

    Pi = np.zeros_like(Chi)
    W = np.zeros_like(Chi)
    ones = np.eye(n_orb)
    for w in range(Chi.shape[0]):
        Pi[w] = Chi[w] @ np.linalg.pinv(U[w] @ Chi[w] - ones)
        W[w] = U[w] - U[w] @ Chi[w] @ U[w] - V_dd
    return Pi, W, Chi


def postprocess_pi(solver, h_int, D0_iw, degenerate_blk=None):
    r"""Post-process the polarization and screened interaction from the CT-HYB solver.

    Steps:
    1. Subtract the plateau of ``nn_tau``, its mean over tau in [beta/4, 3 beta/4]
    2. DLR fit with ``w_max = min(dlr_wmax, pi / (4 dtau))``, evaluated on the bosonic DLR mesh
    3. Polarization and screened interaction with :math:`U(\nu) = V + D^0(\nu)`, :math:`V`
       the density-density part of ``h_int`` (:func:`pi_w_from_chi`)

    Parameters
    ----------
    solver : triqs_cthyb.Solver
        After a solve with ``measure_nn_tau``.
    h_int : Operator
        The interaction of the solve.
    D0_iw : Block2Gf
        Retarded density-density interaction on a bosonic MeshDLRImFreq.
    degenerate_blk : list of lists of int, optional
        Groups of degenerate blocks.

    Returns
    -------
    dict
        ``Pi_iw``, ``W_iw`` and ``Chi_iw``: real-valued Gf of target shape (n_orb, n_orb) on the
        mesh of ``D0_iw``.
    """
    gf_struct = solver.gf_struct
    block, index_in_block, spin, orbital = build_color_tables(gf_struct)
    bl0 = gf_struct[0][0]
    mesh_b = D0_iw[bl0, bl0].mesh

    # 1.-2. connected correlator on the bosonic DLR mesh
    nodes = 2 * np.array([iw.index for iw in mesh_b])
    chi, _ = chi_from_q_tau(solver.nn_tau, gf_struct, nodes, mesh_b.beta, mesh_b.w_max, mesh_b.eps)

    # 3.-4. symmetrization and Dyson equation
    offset = block_offsets(gf_struct)
    n_color = len(block)
    D = np.zeros((len(mesh_b), n_color, n_color))
    for n1, (bl1, R1) in enumerate(gf_struct):
        for n2, (bl2, R2) in enumerate(gf_struct):
            D[:, offset[n1]:offset[n1] + R1, offset[n2]:offset[n2] + R2] = np.asarray(D0_iw[bl1, bl2].data).real
    V = _density_density_matrix(h_int, gf_struct)
    V = _symmetrize_color_matrix(V, degenerate_blk, block, index_in_block, spin, orbital)

    Pi, W, Chi = pi_w_from_chi(chi, V, D, gf_struct, degenerate_blk)
    Pi_iw = Gf(mesh=mesh_b, target_shape=Pi.shape[1:])
    W_iw = Pi_iw.copy()
    Chi_iw = Pi_iw.copy()
    Pi_iw.data[:] = Pi
    W_iw.data[:] = W
    Chi_iw.data[:] = Chi

    return {
        'Pi_iw': Pi_iw,
        'W_iw': W_iw,
        'Chi_iw': Chi_iw,
    }


def _run_solver(Delta_iw, h_loc0, h_int, D0_iw, solve_density_only, **solver_params):
    """Set up the solver, run the Monte Carlo, and return (S, h_loc0 as block matrices)."""
    mesh = Delta_iw.mesh
    if not isinstance(mesh, MeshDLRImFreq):
        raise NotImplementedError(f"Unsupported mesh type: {type(mesh)}")
    gf_struct = [(bl, gf.target_shape[0]) for (bl, gf) in Delta_iw]
    h_loc0_op, h_loc0_bl = _canonicalize_h_loc0(h_loc0, gf_struct)

    solver_params = solver_params.copy()
    constr_params = dict(beta=mesh.beta, gf_struct=gf_struct, delta_interface=True,
                         n_iw=solver_params.pop('n_iw', int(2 * mesh.values()[-1].n)),
                         n_tau=solver_params.pop('n_tau', 10001), n_l=solver_params.pop('n_l', 40))
    if 'n_tau_bosonic' in solver_params:
        constr_params['n_tau_bosonic'] = solver_params.pop('n_tau_bosonic')
    S = Solver(**constr_params)

    for bl, g in S.Delta_tau:
        g << make_gf_imtime(make_gf_dlr(Delta_iw[bl]), len(g.mesh))
    if D0_iw is not None:
        for bl1, bl2 in D0_iw.indices:
            g = S.D0_tau[bl1, bl2]
            g.data[:] = np.asarray(make_gf_imtime(make_gf_dlr(D0_iw[bl1, bl2]), len(g.mesh)).data).real

    solver_params['measure_density_matrix'] = True
    solver_params['use_norm_as_weight'] = True
    solver_params['perform_post_proc'] = False
    # the DLR grid of the nn_tau measurement is that of the input mesh
    solver_params.setdefault('dlr_w_max', mesh.w_max)
    solver_params.setdefault('dlr_eps', mesh.eps)
    solver_params['measure_G_tau'] = not solve_density_only
    if solve_density_only:
        solver_params['measure_nn_tau'] = False
    S.solve(h_loc0=h_loc0_op, h_int=h_int, **solver_params)
    return S, h_loc0_bl


def solve_generic(Delta_iw, h_loc0, h_int, D0_iw=None, postprocess=None, symmetrize_func=None,
                  degenerate_blk=None, **solver_params):
    """Solve the quantum impurity problem using CT-HYB.

    Parameters
    ----------
    Delta_iw : BlockGf
        Hybridization function on a MeshDLRImFreq.
    h_loc0 : Operator | list[np.ndarray]
        Local non-interacting Hamiltonian. Accepted as either a many_body_operator
        or an iterable of dense block matrices (one per block in Delta_iw).
    h_int : Operator
        Interaction Hamiltonian.
    D0_iw : Block2Gf, optional
        Retarded density-density interaction on the bosonic MeshDLRImFreq with the DLR
        parameters of Delta_iw.
    postprocess : str | TailFitParams | None, optional
        ``None``: return the raw solver output; ``'dyson'``: plain Dyson equation;
        ``TailFitParams(...)``: Dyson equation followed by tail fitting.
    symmetrize_func : callable, optional
        Symmetrization function for post-processing, ``symmetrize_func(obj, degenerate_blk)``.
    degenerate_blk : list of lists of int, optional
        Groups of degenerate blocks the post-processing symmetrizes over.
    **solver_params
        Parameters passed to the cthyb solver, and n_iw, n_tau, n_l and n_tau_bosonic of its
        constructor. With ``measure_nn_tau`` and a D0_iw, the density correlator is
        post-processed to the polarization and the screened interaction.

    Returns
    -------
    CthybResults
    """
    S, h_loc0_bl = _run_solver(Delta_iw, h_loc0, h_int, D0_iw, solve_density_only=False, **solver_params)
    if postprocess is None:
        return CthybResults(Solver=S)
    pp_results = postprocess_sigma(S, Delta_iw, h_loc0_bl, h_int, D0_iw, postprocess, symmetrize_func, degenerate_blk)
    if D0_iw is not None and solver_params.get('measure_nn_tau', False):
        pp_results.update(postprocess_pi(S, h_int, D0_iw, degenerate_blk))
    return CthybResults(Solver=S, **pp_results)


def solve_density(Delta_iw, h_loc0, h_int, D0_iw=None, **solver_params):
    """Solve the quantum impurity problem using CT-HYB, measuring only the density matrix.

    Parameters as :func:`solve_generic`, without the post-processing ones.

    Returns
    -------
    SolverResults
        With ``density_matrix`` (list of matrices, ``rho[a, b] = <cdag_b c_a>``) and ``Solver``.
    """
    S, _ = _run_solver(Delta_iw, h_loc0, h_int, D0_iw, solve_density_only=True, **solver_params)
    rho, _ = density_matrix(S)
    return SolverResults(density_matrix=rho, Solver=S)
