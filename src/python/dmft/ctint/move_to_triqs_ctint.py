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
Code of the CT-INT backend whose place is the TRIQS/ctint library, written as it would stand
there: it imports only the library, TRIQS and NumPy, prints and logs nothing, and follows the
library's code style. The adapter calls ``solve_generic`` or ``solve_density``.

Functional interface, as ``solve_generic.py`` and ``postprocessing.py`` of ``triqs_ctseg``:

``solve_generic``, ``solve_density``
    Build the solver from the hybridization, solve, post-process.
``postprocess_sigma``, ``postprocess_pi``
    Self-energy; polarization and screened interaction.
``CtintResults``
    ``triqs.solver_utils.SolverResults`` with ``Pi_iw``, ``W_iw`` and ``Chi_iw``.

Variants of methods of ``triqs_ctint.Solver``, with the solver as first argument in place of
``self``; every departure from the library's body is marked ``# addition:``:

``solve``
    Builds the :math:`\alpha`-tensor with the two functions below.
``find_alpha_from_HF_solver``
    Added: (1) the static Hartree field of ``D0`` in the Hartree-Fock reference; (2) the
    direction of the shifts of a ``D0`` vertex from the sign of ``D0(tau)``. Not carried over:
    the warm start from the previous solve.
``trivial_alpha``
    Added: (2); (3) the direction of the shifts of a static vertex from the sign of its coupling.
``d0_directions``
    The direction rule of (2). No counterpart in the library.
"""
from dataclasses import dataclass
from typing import Any

import numpy as np
import triqs.utility.mpi as mpi
from triqs.gfs import Gf, MeshImFreq, MeshDLRImFreq, make_gf_dlr, make_gf_imtime, fit_gf_dlr, inverse, iOmega_n
from triqs.operators import Operator, n as n_op
from triqs.operators.util.extractors import block_matrix_from_op, extract_U_dict2, dict_to_matrix
from triqs.solver_utils import SolverResults
from triqs_hartree_fock import ImpuritySolver as HFSolver
from triqs_ctint import Solver
from triqs_ctint.solver_core import SolverCore, SolveParamsT


# a D0 channel whose largest |D0(tau)| is below this is taken as absent
_D0_ZERO = 1e-12
# controls of the iteration of the D0 Hartree field: fraction of the new occupations taken in
# each iteration, largest change of an occupation at convergence, largest number of iterations
_HF_MIX, _HF_TOL, _HF_MAX_ITER = 0.5, 1e-8, 200


def d0_directions(solver):
    r"""Direction of the two shifts of every ``D0`` vertex, from the sign of ``D0(tau)``.

    A channel that changes sign takes the direction of its largest :math:`|D^0(\tau)|`; a
    channel that vanishes counts as attractive.

    Parameters
    ----------
    solver : triqs_ctint.Solver
        Built with ``use_D``; ``D0_iw`` must be set.

    Returns
    -------
    numpy.ndarray
        ``+1`` (repulsive: opposite directions) or ``-1`` (attractive: same direction) for every
        ``D0`` vertex, in the order of its label
        ``d = ibl1 * n_bl * R * R + ibl2 * R * R + a * R + b``.
    """
    gf_struct = solver.constr_params.gf_struct
    n_bl, R = len(gf_struct), gf_struct[0][1]
    n_tau = solver.constr_params.n_tau_dynamical_interactions
    sign = -np.ones(n_bl * n_bl * R * R)
    for ibl1, (bl1, _) in enumerate(gf_struct):
        for ibl2, (bl2, _) in enumerate(gf_struct):
            D0_tau = np.asarray(make_gf_imtime(make_gf_dlr(solver.D0_iw[bl1, bl2]), n_tau).data).real
            for a in range(R):
                for b in range(R):
                    d = ibl1 * n_bl * R * R + ibl2 * R * R + a * R + b
                    channel = D0_tau[:, a, b]
                    if np.abs(channel).max() < _D0_ZERO:
                        continue
                    sign[d] = np.sign(channel[np.abs(channel).argmax()])
    return sign


def _hartree_fock_density(solver, h_int):
    r"""Density matrix of the self-consistent Hartree-Fock solution.

    With ``use_D`` the static Hartree field of the retarded interaction,

    .. math:: \Sigma^{D}_{aa} = \sum_b \bigl[D^0_{ab}(i\nu=0) + D^0_{ba}(i\nu=0)\bigr]\,\rho_{bb},

    is included and iterated to self-consistency.

    Parameters
    ----------
    solver : triqs_ctint.Solver
        ``G0_iw`` and, with ``use_D``, ``D0_iw`` must be set.
    h_int : Operator

    Returns
    -------
    dict
        Block name -> real symmetric ``(R, R)`` matrix.

    Raises
    ------
    RuntimeError
        The iteration of the ``D0`` Hartree field does not converge.
    """
    gf_struct = solver.constr_params.gf_struct

    # Create HF solver instance on the same DLR mesh as ctint
    hf_solver = HFSolver(
        gf_struct=gf_struct,
        mesh=solver.G0_iw.mesh,
        dc=False,
        force_real=True
    )

    def density():
        return {bl: 0.5 * (np.asarray(hf_solver.density[bl]) + np.asarray(hf_solver.density[bl]).T).real
                for bl, _ in gf_struct}

    def hf_solve():
        hf_solver.solve(
            h_int=h_int,
            with_fock=True,
            one_shot=False,
            method='krylov',
            tol=1e-10
        )

    if not solver.constr_params.use_D:
        hf_solver.G0_iw << solver.G0_iw
        hf_solve()
        return density()

    # addition: the static Hartree field of D0, iterated with the occupations
    D0_static = _D0_static(solver)
    G0_inv = {bl: np.linalg.inv(np.asarray(solver.G0_iw[bl].data)) for bl, _ in gf_struct}
    occ = {bl: np.diag(np.asarray(make_gf_dlr(solver.G0_iw[bl]).density())).real.copy() for bl, _ in gf_struct}
    for _ in range(_HF_MAX_ITER):
        for bl1, _ in gf_struct:
            field = sum((D0_static[bl1, bl2] + D0_static[bl2, bl1].T) @ occ[bl2] for bl2, _ in gf_struct)
            hf_solver.G0_iw[bl1].data[:] = np.linalg.inv(G0_inv[bl1] - np.diag(field)[None])
        # Sigma_HF of the previous iteration is the starting point of the root search
        hf_solve()
        rho = density()
        change = max(np.abs(np.diag(rho[bl]) - occ[bl]).max() for bl, _ in gf_struct)
        if change < _HF_TOL:
            return rho
        occ = {bl: (1.0 - _HF_MIX) * occ[bl] + _HF_MIX * np.diag(rho[bl]) for bl, _ in gf_struct}
    raise RuntimeError(f"The Hartree field of D0 did not converge in {_HF_MAX_ITER} iterations "
                       f"(last change of an occupation {change:.2e})")


def find_alpha_from_HF_solver(solver, solve_params):
    r"""Determine the :math:`\alpha`-tensor from a self-consistent Hartree-Fock solution.

    Parameters
    ----------
    solver : triqs_ctint.Solver
        ``G0_iw`` and, with ``use_D``, ``D0_iw`` must be set.
    solve_params : dict
        The solve parameters. Must contain ``h_int``. ``delta`` (two-component shift, default ``[0.1, 0.1]``) and ``n_s`` (number of
        auxiliary spins, ``1`` or ``2``; default ``2``) are read; ``delta`` is removed and
        ``n_s`` is written back.

    Returns
    -------
    numpy.ndarray
        The :math:`\alpha`-tensor of shape ``(n_terms + n_D0, 2, 2, n_s)``.
    """
    gf_struct = solver.constr_params.gf_struct
    h_int = solve_params['h_int']
    delta = solve_params.pop('delta', [0.1, 0.1])
    n_s = solve_params.get('n_s', 2)
    assert n_s in [1, 2], "Solve parameter n_s has to be either 1 or 2 for automatic alpha mode"

    # The number of terms in h_int determines the leading dimension of alpha
    n_terms = len(list(h_int))

    # addition: the Hartree-Fock solution includes the static Hartree field of D0
    density = _hartree_fock_density(solver, h_int)

    # Determine number of D0 alpha entries
    n_D0_total = 0
    if solver.constr_params.use_D:
        block_names = [bl for bl, _ in gf_struct]
        n_bl = len(block_names)
        R = gf_struct[0][1]
        n_D0_total = n_bl * n_bl * R * R

    # Build alpha tensor from HF density with delta shift for n_s spin components
    alpha = np.zeros((n_terms + n_D0_total, 2, 2, n_s))
    for n, (term, coeff) in enumerate(h_int):
        bl0, bl1, u0, u0p, u1, u1p = solver._indices_from_quartic_term(term)
        n00 = density[bl0][u0p, u0]
        n01 = density[bl0][u0p, u1] * (bl0 == bl1)
        n11 = density[bl1][u1p, u1]
        has_offdiag = abs(n01) > 1e-6
        for s in range(n_s):
            sgn = 1 - 2 * s # delta sign for each aux spin component
            alpha[n, 0, 0, s] = n00 - np.sign(coeff) * sgn * delta[0]
            alpha[n, 0, 1, s] = n01 + sgn * delta[1] * has_offdiag
            alpha[n, 1, 0, s] = n01 + np.sign(coeff) * sgn * delta[1] * has_offdiag
            alpha[n, 1, 1, s] = n11 + sgn * delta[0]

    # Fill D0 alpha entries with per-orbital diagonal densities
    if n_D0_total > 0:
        # addition: the direction of the first shift follows the sign of D0(tau)
        d0_sign = d0_directions(solver)
        for ibl1, (bl1, _) in enumerate(gf_struct):
            for ibl2, (bl2, _) in enumerate(gf_struct):
                for a in range(R):
                    for b in range(R):
                        d = ibl1 * n_bl * R * R + ibl2 * R * R + a * R + b
                        for s in range(n_s):
                            sgn = 1 - 2 * s
                            alpha[n_terms + d, 0, 0, s] = density[bl1][a, a] - d0_sign[d] * sgn * delta[0]
                            alpha[n_terms + d, 1, 1, s] = density[bl2][b, b] + sgn * delta[0]

    alpha = mpi.bcast(alpha, root=0)

    # Make sure to set n_s as provided by the user
    solve_params['n_s'] = n_s

    return alpha


def trivial_alpha(solver, solve_params):
    r"""Build a simple :math:`\alpha`-tensor from a half-filling ansatz.

    Parameters
    ----------
    solver : triqs_ctint.Solver
        With ``use_D``, ``D0_iw`` must be set.
    solve_params : dict
        The solve parameters. Must contain ``h_int``, with density-density terms only, and
        ``n_s``, which must be ``2``. ``delta`` (two-component shift, default
        ``[0.5 + 1e-2, 1e-2]``) is read and removed.

    Returns
    -------
    numpy.ndarray
        The :math:`\alpha`-tensor of shape ``(n_terms + n_D0, 2, 2, 2)``.

    Raises
    ------
    NotImplementedError
        If the interaction contains spin-flip or pair-hopping terms.
    ValueError
        If a term has an unrecognised structure.
    """
    h_int = solve_params['h_int']
    n_terms = len(list(h_int))
    delta = solve_params.pop('delta', [0.5 + 1e-2, 1e-2])
    gf_struct = solver.constr_params.gf_struct

    # Determine number of D0 alpha entries
    n_D0_total = 0
    if solver.constr_params.use_D:
        n_bl = len(gf_struct)
        R = gf_struct[0][1]
        n_D0_total = n_bl * n_bl * R * R

    assert solve_params['n_s'] == 2
    alpha = np.zeros((n_terms + n_D0_total, 2, 2, 2))
    for l, (term, coeff) in enumerate(h_int):
        bl0, bl1, u0, u0p, u1, u1p = solver._indices_from_quartic_term(term)
        same_block = bl0 == bl1
        diag_u = u0 == u0p and u1 == u1p

        if not diag_u:
            if not same_block and u0 == u1p and u1 == u0p:
                raise NotImplementedError("Spin-flip terms are not yet treated")
            if not same_block and u0 == u1 and u0p == u1p:
                raise NotImplementedError("Pair-hopping terms are not yet treated")
            raise ValueError("Unknown term type")

        # density-density terms with diagonal u indices
        use_offdiag = same_block and u0 != u1
        d0, d1 = delta[0], delta[1] if use_offdiag else 0.0
        # addition: the direction of the first shift follows the sign of the coupling
        sgn_u = np.sign(np.real(coeff))
        alpha[l, ..., 0] = [[0.5 + sgn_u * d0,  d1], [-d1, 0.5 - d0]]
        alpha[l, ..., 1] = [[0.5 - sgn_u * d0, -d1], [ d1, 0.5 + d0]]

    # Fill D0 alpha entries with trivial density (0.5) + delta shifts
    if n_D0_total > 0:
        # addition: the direction of the first shift follows the sign of D0(tau)
        d0_sign = d0_directions(solver)
        for ibl1 in range(n_bl):
            for ibl2 in range(n_bl):
                for a in range(R):
                    for b in range(R):
                        d = ibl1 * n_bl * R * R + ibl2 * R * R + a * R + b
                        alpha[n_terms + d, 0, 0, 0] = 0.5 + d0_sign[d] * delta[0]
                        alpha[n_terms + d, 1, 1, 0] = 0.5 - delta[0]
                        alpha[n_terms + d, 0, 0, 1] = 0.5 - d0_sign[d] * delta[0]
                        alpha[n_terms + d, 1, 1, 1] = 0.5 + delta[0]

    return alpha


def solve(solver, **solve_params):
    r"""Solve the impurity problem.

    If no ``alpha`` is given, the :math:`\alpha`-tensor is built from ``alpha_mode``
    (``"automatic"``, the default, or ``"trivial"``) and ``delta``.

    Parameters
    ----------
    solver : triqs_ctint.Solver
        ``G0_iw`` and, with ``use_D``, ``D0_iw`` must be set.
    **solve_params
        The solve parameters of ``triqs_ctint.Solver.solve``.

    Returns
    -------
    The status of the core solver.

    Raises
    ------
    ValueError
        ``delta`` with a number of components other than two, or an unknown ``alpha_mode``.
    """
    assert 'n_cycles' in solve_params, "Solve parameter n_cycles required"

    if 'alpha' not in solve_params:

        # Normalize delta to a 2-element list
        delta = solve_params.get('delta', [0.1, 0.1])
        if np.isscalar(delta):
            solve_params['delta'] = [delta, delta]
        elif len(delta) != 2:
            raise ValueError("delta must have exactly two components")

        alpha_mode = solve_params.pop('alpha_mode', "automatic")
        if alpha_mode == "automatic":
            alpha = find_alpha_from_HF_solver(solver, solve_params)
        elif alpha_mode == "trivial":
            alpha = trivial_alpha(solver, solve_params)
        else:
            raise ValueError(f"No such alpha_mode: {alpha_mode}")
        solve_params['alpha'] = alpha

    solve_status = SolverCore.solve(solver, SolveParamsT(**solve_params))
    return solve_status


# =============================================================================
# Functional interface
# =============================================================================

def _canonicalize_h_loc0(h_loc0, gf_struct):
    """h_loc0 as dense block matrices, from a many_body_operator or an iterable of matrices."""
    if isinstance(h_loc0, Operator):
        return block_matrix_from_op(h_loc0, gf_struct)
    return [np.asarray(m) for m in h_loc0]


def _D0_static(solver):
    """``D0(i nu = 0)`` per pair of blocks, real ``(R, R)`` matrices."""
    gf_struct = solver.constr_params.gf_struct
    iw0 = MeshImFreq(beta=solver.constr_params.beta, statistic="Boson", n_iw=2)(0)
    return {(bl1, bl2): np.asarray(make_gf_dlr(solver.D0_iw[bl1, bl2])(iw0)).real
            for bl1, _ in gf_struct for bl2, _ in gf_struct}


def _density_matrix(solver):
    """Measured density matrix per block, made Hermitian: ``rho[a, b] = <cdag_b c_a>``.

    The elements ab and ba carry independent Monte Carlo noise.
    """
    return [0.5 * (np.asarray(rho, dtype=complex) + np.asarray(rho, dtype=complex).conj().T)
            for rho in solver.density]


def _sigma_hartree_fock(solver, h_int):
    """Hartree-Fock self-energy from the measured density matrices.

    Parameters
    ----------
    solver : triqs_ctint.Solver
        After a solve. With ``use_D`` the static Hartree field of ``D0`` is included.
    h_int : Operator
        Terms ``coef * cdag_i cdag_j c_k c_l``.

    Returns
    -------
    list of numpy.ndarray
        One ``(R, R)`` matrix per block.
    """
    gf_struct = solver.constr_params.gf_struct
    index = {bl: n for n, (bl, _) in enumerate(gf_struct)}
    rho = _density_matrix(solver)
    sigma = [np.zeros((R, R), dtype=complex) for _, R in gf_struct]

    def ev(x, y):                # <cdag_x c_y>
        return rho[x[0]][y[1], x[1]] if x[0] == y[0] else 0.0

    def add(x, y, value):        # coefficient of cdag_x c_y
        if x[0] == y[0]:
            sigma[x[0]][x[1], y[1]] += value

    for term, coef in h_int:
        i, j, k, l = [(index[bl], int(u)) for _, (bl, u) in term]
        add(i, l, coef * ev(j, k))
        add(j, k, coef * ev(i, l))
        add(i, k, -coef * ev(j, l))
        add(j, l, -coef * ev(i, k))

    if solver.constr_params.use_D:
        D0_static = _D0_static(solver)
        for bl1, _ in gf_struct:
            field = sum((D0_static[bl1, bl2] + D0_static[bl2, bl1].T) @ np.diag(rho[index[bl2]]).real
                        for bl2, _ in gf_struct)
            sigma[index[bl1]] += np.diag(field)
    return sigma


def _mirror(mesh):
    """Position of the fermionic Matsubara frequency ``-iw`` for every ``iw`` of the mesh."""
    position = {iw.index: i for i, iw in enumerate(mesh)}
    return [position[-iw.index - 1] for iw in mesh]


def _make_hermitian(g):
    """Impose ``g_ij(iw) = g_ji(-iw)^*`` on a matrix-valued function of a fermionic DLR mesh, in place."""
    data = np.asarray(g.data)
    g.data[:] = 0.5 * (data + data[_mirror(g.mesh)].conj().transpose(0, 2, 1))


def postprocess_sigma(solver, h_int, symmetrize_func=None, degenerate_blk=None):
    """Post-process the self-energy from the CT-INT solver.

    Parameters
    ----------
    solver : triqs_ctint.Solver
        After a solve with ``measure_M_tau`` and ``post_process``.
    h_int : Operator
        The interaction of the solve.
    symmetrize_func : callable, optional
        ``symmetrize_func(obj, degenerate_blk)`` for a BlockGf and for a list of block
        matrices; applied only if ``degenerate_blk`` is given.
    degenerate_blk : list of lists of int, optional
        Groups of degenerate blocks.

    Returns
    -------
    dict
        ``G_iw`` and ``Sigma_dynamic`` (BlockGf on the fermionic DLR mesh) and
        ``Sigma_HartreeFock`` (list of matrices, one per block).
    """
    def symmetrize(obj):
        if symmetrize_func is not None and degenerate_blk:
            return symmetrize_func(obj, degenerate_blk)
        return obj

    Sigma_dynamic = solver.Sigma_dyn_iw.copy()
    for _, g in Sigma_dynamic:
        _make_hermitian(g)
    Sigma_dynamic << symmetrize(Sigma_dynamic)

    Sigma_HartreeFock = symmetrize(_sigma_hartree_fock(solver, h_int))

    G_iw = solver.G_iw.copy()
    G_iw << symmetrize(G_iw)

    return {
        'G_iw': G_iw,
        'Sigma_dynamic': Sigma_dynamic,
        'Sigma_HartreeFock': list(Sigma_HartreeFock),
    }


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


def postprocess_pi(solver, h_int, degenerate_blk=None):
    r"""Post-process the polarization and screened interaction from the CT-INT solver.

    Steps:
    1. Subtract the plateau of ``chiAB_tau``, its mean over tau in [beta/4, 3 beta/4]
    2. DLR fit with ``w_max = min(dlr_wmax, pi / (4 dtau))``, evaluated on the bosonic DLR mesh
    3. Polarization and screened interaction with :math:`U(\nu) = V + 2 D^0(\nu)`
       (:func:`pi_w_from_chi`)

    Parameters
    ----------
    solver : triqs_ctint.Solver
        With ``use_D``, after a solve with ``measure_chiAB_tau`` and ``chi_A_vec = chi_B_vec``
        the densities of all colours in ``gf_struct`` order.
    h_int : Operator
        The interaction of the solve.
    degenerate_blk : list of lists of int, optional
        Groups of degenerate blocks.

    Returns
    -------
    dict
        ``Pi_iw``, ``W_iw`` and ``Chi_iw``: real-valued Gf of target shape (n_orb, n_orb) on the
        bosonic DLR mesh of ``D0_iw``.
    """
    gf_struct = solver.constr_params.gf_struct
    bl0 = gf_struct[0][0]
    mesh_b = solver.D0_iw[bl0, bl0].mesh
    beta = mesh_b.beta

    # 1. connected part of chiAB(tau)
    chi_tau = solver.chiAB_tau.copy()
    data = np.asarray(solver.chiAB_tau.data).real
    n_tau = data.shape[0]
    plateau = data[n_tau // 4:n_tau - n_tau // 4].mean(axis=0)
    chi_tau.data[:] = data - plateau

    # 2. DLR fit and evaluation on the bosonic DLR mesh
    dtau = beta / (n_tau - 1)
    w_max = float(min(mesh_b.w_max, np.pi / (4.0 * dtau)))
    chi_dlr = fit_gf_dlr(chi_tau, w_max=w_max, eps=mesh_b.eps, symmetrize=True)
    iw_mesh = MeshImFreq(beta=beta, statistic="Boson", n_iw=max(abs(iw.index) for iw in mesh_b) + 2)
    chi = np.array([np.asarray(chi_dlr(iw_mesh(iw.index))).real for iw in mesh_b])

    # 3. the action of CT-INT carries no 1/2 in front of D0
    offset = np.cumsum([0] + [R for _, R in gf_struct])
    n_color = int(offset[-1])
    D = np.zeros((len(mesh_b), n_color, n_color))
    for n1, (bl1, R1) in enumerate(gf_struct):
        for n2, (bl2, R2) in enumerate(gf_struct):
            D[:, offset[n1]:offset[n1] + R1, offset[n2]:offset[n2] + R2] = \
                2.0 * np.asarray(solver.D0_iw[bl1, bl2].data).real
    V = np.real(np.asarray(dict_to_matrix(extract_U_dict2(h_int), gf_struct=gf_struct)))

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


@dataclass
class CtintResults(SolverResults):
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


def _run_solver(Delta_iw, h_loc0, h_int, D0_iw, solve_density_only, **solver_params):
    """Set up the solver, run the Monte Carlo, and return the solver."""
    mesh = Delta_iw.mesh
    if not isinstance(mesh, MeshDLRImFreq):
        raise NotImplementedError(f"Unsupported mesh type: {type(mesh)}")
    gf_struct = [(bl, gf.target_shape[0]) for (bl, gf) in Delta_iw]
    h_loc0_bl = _canonicalize_h_loc0(h_loc0, gf_struct)

    solver_params = solver_params.copy()
    constr_params = dict(beta=mesh.beta, gf_struct=gf_struct, dlr_wmax=mesh.w_max, dlr_eps=mesh.eps)
    for key in ('n_tau', 'n_tau_dynamical_interactions'):
        if key in solver_params:
            constr_params[key] = solver_params.pop(key)
    if D0_iw is not None:
        constr_params['use_D'] = True
    S = Solver(**constr_params)

    for n, (bl, _) in enumerate(gf_struct):
        S.G0_iw[bl] << inverse(iOmega_n - h_loc0_bl[n] - Delta_iw[bl])
        # the core solver requires G0_ij(iw) = G0_ji(-iw)^*, which the inversion gives to
        # rounding only
        _make_hermitian(S.G0_iw[bl])
    if D0_iw is not None:
        for bl1, bl2 in D0_iw.indices:
            S.D0_iw[bl1, bl2] << D0_iw[bl1, bl2]

    solver_params['measure_density'] = True
    solver_params['measure_M_tau'] = not solve_density_only
    solver_params['post_process'] = not solve_density_only
    if solve_density_only:
        solver_params['measure_chiAB_tau'] = False
    elif solver_params.get('measure_chiAB_tau', False):
        # postprocess_pi takes the correlator of the densities of all colours
        densities = [n_op(bl, u) for bl, R in gf_struct for u in range(R)]
        solver_params['chi_A_vec'] = densities
        solver_params['chi_B_vec'] = densities
    solve(S, h_int=h_int, **solver_params)
    return S


def solve_generic(Delta_iw, h_loc0, h_int, D0_iw=None, symmetrize_func=None, degenerate_blk=None,
                  **solver_params):
    """Solve the impurity problem using CT-INT.

    Parameters
    ----------
    Delta_iw : BlockGf
        Hybridization function on a MeshDLRImFreq. The solver is built on its DLR parameters.
    h_loc0 : Operator | list[np.ndarray]
        Local non-interacting Hamiltonian. Accepted as either a many_body_operator
        or an iterable of dense block matrices (one per block in Delta_iw).
    h_int : Operator
        Interaction Hamiltonian, density-density.
    D0_iw : Block2Gf, optional
        Retarded density-density interaction, as ``triqs_ctint.Solver.D0_iw`` takes it, on the
        bosonic MeshDLRImFreq with the DLR parameters of Delta_iw.
    symmetrize_func : callable, optional
        Symmetrization function for post-processing, ``symmetrize_func(obj, degenerate_blk)``.
    degenerate_blk : list of lists of int, optional
        Groups of degenerate blocks the post-processing symmetrizes over.
    **solver_params
        The solve parameters of ``triqs_ctint.Solver.solve`` (n_cycles, alpha_mode, delta, ...)
        and, of its constructor, n_tau and n_tau_dynamical_interactions. With
        ``measure_chiAB_tau`` and a D0_iw, the correlator of the densities of all colours is
        measured and post-processed to the polarization and the screened interaction.

    Returns
    -------
    CtintResults
        With ``G_iw``, ``Sigma_dynamic`` (both on the DLR mesh of Delta_iw),
        ``Sigma_HartreeFock``, ``density_matrix`` (Hermitian) and ``Solver``; with the density correlator
        also ``Pi_iw``, ``W_iw`` and ``Chi_iw``.
    """
    S = _run_solver(Delta_iw, h_loc0, h_int, D0_iw, solve_density_only=False, **solver_params)
    pp_results = postprocess_sigma(S, h_int, symmetrize_func, degenerate_blk)
    if D0_iw is not None and S.chiAB_tau is not None:
        pp_results.update(postprocess_pi(S, h_int, degenerate_blk))
    return CtintResults(density_matrix=_density_matrix(S), Solver=S, **pp_results)


def solve_density(Delta_iw, h_loc0, h_int, D0_iw=None, **solver_params):
    """Solve the impurity problem with CT-INT, measuring only densities.

    Parameters as :func:`solve_generic`, without the post-processing ones.

    Returns
    -------
    SolverResults
        With ``density_matrix`` and ``Solver``.
    """
    S = _run_solver(Delta_iw, h_loc0, h_int, D0_iw, solve_density_only=True, **solver_params)
    return SolverResults(density_matrix=_density_matrix(S), Solver=S)
