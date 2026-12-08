"""
The alpha-tensor constructions of coqui.dmft.ctint.move_to_triqs_ctint, the variants of
triqs_ctint.Solver.find_alpha_from_HF_solver and Solver.trivial_alpha with a retarded interaction.
The tests use the library alone, so that they can move into it together with the module.
Serial: python -m pytest <this file> -v     (from outside the repository)
MPI:    mpirun -n 2 python -m pytest <this file> -v
"""
import numpy as np
import pytest

pytest.importorskip("triqs", reason="triqs is required for dmft tests")
pytest.importorskip("triqs_ctint", reason="triqs_ctint is required for this backend")

from triqs.gfs import Gf, BlockGf, MeshImFreq, make_gf_dlr
from triqs.operators import n, c, c_dag
from triqs_ctint import Solver
from coqui.dmft.ctint import move_to_triqs_ctint as mt

_BETA = 10.0
_GF_STRUCT = [("up", 2), ("down", 2)]


def _solver(use_D):
  """A solver on two 2x2 blocks with G0 = (iw - h - Delta)^-1: levels 0.3 and 0.8, hopping 0.4
  between the two orbitals of a block (an off-diagonal density), one bath level at 0.2 with V = 1."""
  extra = dict(use_D=True, n_tau_dynamical_interactions=2001) if use_D else {}
  S = Solver(beta=_BETA, gf_struct=_GF_STRUCT, n_tau=2001, dlr_wmax=10.0, dlr_eps=1e-10, **extra)
  h = np.array([[0.3, 0.4], [0.4, 0.8]])
  for name, _ in _GF_STRUCT:
    iw = np.array([1j * (2 * w.index + 1) * np.pi / _BETA for w in S.G0_iw[name].mesh])
    S.G0_iw[name].data[:] = np.linalg.inv(
      (iw - 1.0 / (iw - 0.2))[:, None, None] * np.eye(2) - h[None])
  return S


def _boson(S, weight, omega0):
  """weight * 2 omega0 / (nu^2 + omega0^2) on the bosonic mesh of D0: one sign for all tau."""
  nu = np.array([2 * w.index * np.pi / _BETA for w in S.D0_iw["up", "up"].mesh])
  return weight * 2.0 * omega0 / (nu**2 + omega0**2)


def _set_d0(S, weight=-0.3, omega0=1.0):
  """The same retarded coupling in every channel (attractive for a negative weight)."""
  for name1, _ in _GF_STRUCT:
    for name2, _ in _GF_STRUCT:
      S.D0_iw[name1, name2].data[:] = _boson(S, weight, omega0)[:, None, None]


def _set_d0_per_channel(S):
  """A different attractive coupling in every channel, D0_ab != D0_ba: the weight of the channel
  with label d is -(0.1 + 0.02 d)."""
  for b1, (name1, _) in enumerate(_GF_STRUCT):
    for b2, (name2, _) in enumerate(_GF_STRUCT):
      for a in range(2):
        for b in range(2):
          S.D0_iw[name1, name2].data[:, a, b] = _boson(S, -(0.1 + 0.02 * _label(b1, b2, a, b)), 1.0)


def _label(b1, b2, a, b):
  """Position of the D0 vertex n_{b1,a}(tau) n_{b2,b}(tau') among the D0 vertices."""
  return b1 * 2 * 4 + b2 * 4 + a * 2 + b


# two repulsive terms and one attractive term; the first is inside the block "up"
_H_INT = 2.0 * n("up", 0) * n("up", 1) + 3.0 * n("up", 0) * n("down", 0) - 1.0 * n("up", 1) * n("down", 1)
_H_REPULSIVE = 2.0 * n("up", 0) * n("up", 1) + 3.0 * n("up", 0) * n("down", 0) + 1.0 * n("up", 1) * n("down", 1)


def test_d0_directions():
  """d0_directions gives every D0 vertex the direction of the sign of D0(tau): +1 for a repulsive
  channel, -1 for an attractive or vanishing one, the dominant part's for one that changes sign.

  Setup: _solver(use_D=True); D0 = -0.3 * 2 w0 / (nu^2 + w0^2) with w0 = 1 in every channel
  (negative for all tau), except three channels of the block pair (up, down): (0, 0) with the
  opposite weight (positive for all tau), (0, 1) zero, and (1, 1) the sum of a positive part with
  w0 = 8 and weight 2 and the negative part above (positive near tau = 0 and beta, where |D0| is
  largest, negative in between).

  Cases:
    1. The returned array has one entry per D0 vertex (16), ordered by the library's label.
       - -1 for the attractive channels and for the zero one;
       - +1 for the repulsive channel and for the channel that changes sign.
  """
  S = _solver(use_D=True)
  _set_d0(S)
  S.D0_iw["up", "down"].data[:, 0, 0] = _boson(S, 0.3, 1.0)
  S.D0_iw["up", "down"].data[:, 0, 1] = 0.0
  S.D0_iw["up", "down"].data[:, 1, 1] = _boson(S, 2.0, 8.0) + _boson(S, -0.3, 1.0)
  sign = mt.d0_directions(S)
  assert sign.shape == (16,)
  special = {_label(0, 1, 0, 0): 1.0, _label(0, 1, 0, 1): -1.0, _label(0, 1, 1, 1): 1.0}
  for d in range(16):
    assert sign[d] == special.get(d, -1.0)


def test_trivial_alpha():
  """trivial_alpha is the library's Solver.trivial_alpha with the direction of the two shifts of a
  vertex set by the sign of its coupling.

  Setup: _solver; delta [0.51, 0.01]; _H_INT (two repulsive terms and one attractive) or
  _H_REPULSIVE; with use_D the attractive D0 of _set_d0 with the channel (up, down), (0, 0) made
  repulsive.

  Cases:
    1. Without use_D, _H_REPULSIVE: the tensor equals the library's own, entry by entry.
    2. With use_D, _H_INT: shape (3 + 16, 2, 2, 2).
       - a repulsive term has its two diagonal entries on opposite sides of 0.5, the attractive
         term on the same side, for both auxiliary spins;
       - the term inside a block has the cross entries +0.01 and -0.01, exchanged between the two
         auxiliary spins; every other vertex has none;
       - an attractive D0 vertex has both diagonal entries on the same side, the repulsive one on
         opposite sides;
       - the mean over the auxiliary spins is 0.5 on every diagonal entry and 0 on every cross entry.
    3. A pair-hopping term raises NotImplementedError, as in the library.
  """
  delta = [0.51, 0.01]
  plain = _solver(use_D=False)
  ours = mt.trivial_alpha(plain, dict(h_int=_H_REPULSIVE, n_s=2, delta=list(delta)))
  theirs = plain.trivial_alpha(dict(h_int=_H_REPULSIVE, n_s=2, delta=list(delta)))
  assert np.array_equal(ours, theirs)

  S = _solver(use_D=True)
  _set_d0(S)
  S.D0_iw["up", "down"].data[:, 0, 0] = _boson(S, 0.3, 1.0)
  alpha = mt.trivial_alpha(S, dict(h_int=_H_INT, n_s=2, delta=list(delta)))
  assert alpha.shape == (3 + 16, 2, 2, 2)
  side = np.sign(alpha - 0.5)
  for l, (term, coeff) in enumerate(_H_INT):
    same_side = side[l, 0, 0] * side[l, 1, 1]
    assert np.all(same_side == -np.sign(coeff))
    inside_block = term[0][1][0] == term[1][1][0]
    if inside_block:
      assert np.allclose(alpha[l, 0, 1], [0.01, -0.01]) and np.allclose(alpha[l, 1, 0], [-0.01, 0.01])
    else:
      assert np.all(alpha[l, 0, 1] == 0.0) and np.all(alpha[l, 1, 0] == 0.0)
  for d in range(16):
    expected = -1.0 if d == _label(0, 1, 0, 0) else 1.0
    assert np.all(side[3 + d, 0, 0] * side[3 + d, 1, 1] == expected)
  assert np.all(alpha[3:, 0, 1] == 0.0) and np.all(alpha[3:, 1, 0] == 0.0)
  mean = alpha.mean(axis=-1)
  assert np.allclose(mean[:, 0, 0], 0.5) and np.allclose(mean[:, 1, 1], 0.5)
  assert np.allclose(mean[:, 0, 1], 0.0) and np.allclose(mean[:, 1, 0], 0.0)

  with pytest.raises(NotImplementedError, match="Pair-hopping"):
    mt.trivial_alpha(S, dict(h_int=c_dag("up", 0) * c_dag("down", 0) * c("down", 1) * c("up", 1),
                             n_s=2, delta=list(delta)))


def test_find_alpha_from_HF_solver():
  """find_alpha_from_HF_solver is the library's Solver.find_alpha_from_HF_solver with the static
  Hartree field of the retarded interaction in the Hartree-Fock reference.

  Setup: _solver; delta [0.02, 0.02]; _H_REPULSIVE or _H_INT; with use_D the attractive D0 of
  _set_d0_per_channel, different in each of the 16 channels and not symmetric under the exchange
  of its two colours, so that the field of a colour depends on which channels enter it and in
  which order.

  Cases:
    1. Without use_D, _H_REPULSIVE, n_s 2 and n_s 1: the tensor equals the library's own within
       1e-8 (two Hartree-Fock solutions converged to 1e-10; the density matrix is made symmetric
       here).
    2. With use_D and the attractive D0, _H_INT, n_s 2: the tensor is handed to Solver.solve with
       one Monte Carlo cycle, which builds the shifted Weiss field G0_shift_iw from it.
       - The density matrix of G0_shift_iw equals the mean of the tensor over the auxiliary
         spins within 1e-6 (the convergence of the Hartree field of D0 is 1e-8): the occupations
         for the two diagonal entries of every term and of every D0 vertex, the off-diagonal
         density for the two cross entries of the term inside a block. This is the property the
         construction is for: the shifts are centred on the density matrix of the reference the
         library expands around, retarded Hartree field included.
       - That density matrix differs from the one without the retarded field by more than 1e-3,
         so the agreement is not the library's own Hartree-Fock solution.
  """
  delta = [0.02, 0.02]
  plain = _solver(use_D=False)
  for n_s in (2, 1):
    ours = mt.find_alpha_from_HF_solver(plain, dict(h_int=_H_REPULSIVE, n_s=n_s, delta=list(delta)))
    theirs = plain.find_alpha_from_HF_solver(dict(h_int=_H_REPULSIVE, n_s=n_s, delta=list(delta)))
    assert ours.shape == theirs.shape == (3, 2, 2, n_s)
    assert np.abs(ours - theirs).max() < 1e-8

  S = _solver(use_D=True)
  _set_d0_per_channel(S)
  alpha = mt.find_alpha_from_HF_solver(S, dict(h_int=_H_INT, n_s=2, delta=list(delta)))
  S.solve(h_int=_H_INT, alpha=alpha, n_s=2, n_cycles=1, length_cycle=1, n_warmup_cycles=1,
          measure_density=True, measure_M_tau=False, post_process=False, verbosity=0)
  rho = {name: np.asarray(make_gf_dlr(S.G0_shift_iw[name]).density()).real for name, _ in _GF_STRUCT}
  mean = alpha.mean(axis=-1)
  for l, (term, _) in enumerate(_H_INT):
    (bl0, u0), (bl1, u1) = term[0][1], term[1][1]
    assert abs(mean[l, 0, 0] - rho[bl0][u0, u0]) < 1e-6 and abs(mean[l, 1, 1] - rho[bl1][u1, u1]) < 1e-6
    if bl0 == bl1:
      assert abs(mean[l, 0, 1] - rho[bl0][u0, u1]) < 1e-6 and abs(mean[l, 1, 0] - rho[bl0][u0, u1]) < 1e-6
  for b1, (name1, _) in enumerate(_GF_STRUCT):
    for b2, (name2, _) in enumerate(_GF_STRUCT):
      for a in range(2):
        for b in range(2):
          d = 3 + _label(b1, b2, a, b)
          assert abs(mean[d, 0, 0] - rho[name1][a, a]) < 1e-6 and abs(mean[d, 1, 1] - rho[name2][b, b]) < 1e-6
  without_field = plain.find_alpha_from_HF_solver(dict(h_int=_H_INT, n_s=2, delta=list(delta))).mean(axis=-1)
  assert np.abs(mean[:3] - without_field).max() > 1e-3


def test_solve():
  """solve is the library's Solver.solve with the alpha tensor built by this module: it reads
  alpha_mode and delta, or takes a given alpha, and runs the core solver.

  Setup: _solver(use_D=True) with the attractive D0 of _set_d0; _H_INT; one Monte Carlo cycle
  (only the tensor the solver was run with is read back, from last_solve_params).

  Cases:
    1. alpha_mode "trivial" with a scalar delta 0.6: the tensor is that of trivial_alpha with
       delta [0.6, 0.6] (a number means both half-widths).
    2. No alpha_mode (the default "automatic"), delta [0.02, 0.02]: the tensor is that of
       find_alpha_from_HF_solver.
    3. A given alpha is used as it is.
    4. A delta with three components and an unknown alpha_mode each raise ValueError naming it.
  """
  cycles = dict(n_cycles=1, length_cycle=1, n_warmup_cycles=1, measure_density=True, measure_M_tau=False,
                post_process=False, verbosity=0)
  S = _solver(use_D=True)
  _set_d0(S)
  mt.solve(S, h_int=_H_INT, n_s=2, alpha_mode="trivial", delta=0.6, **cycles)
  expected = mt.trivial_alpha(S, dict(h_int=_H_INT, n_s=2, delta=[0.6, 0.6]))
  assert np.array_equal(np.asarray(S.last_solve_params.alpha), expected)

  S = _solver(use_D=True)
  _set_d0(S)
  mt.solve(S, h_int=_H_INT, n_s=2, delta=[0.02, 0.02], **cycles)
  expected = mt.find_alpha_from_HF_solver(S, dict(h_int=_H_INT, n_s=2, delta=[0.02, 0.02]))
  assert np.allclose(np.asarray(S.last_solve_params.alpha), expected, atol=1e-10)

  given = expected + 0.01
  S = _solver(use_D=True)
  _set_d0(S)
  mt.solve(S, h_int=_H_INT, n_s=2, alpha=given, **cycles)
  assert np.array_equal(np.asarray(S.last_solve_params.alpha), given)

  S = _solver(use_D=True)
  _set_d0(S)
  with pytest.raises(ValueError, match="delta"):
    mt.solve(S, h_int=_H_INT, n_s=2, delta=[0.1, 0.1, 0.1], **cycles)
  with pytest.raises(ValueError, match="alpha_mode"):
    mt.solve(S, h_int=_H_INT, n_s=2, alpha_mode="library", **cycles)


def test_solve_generic():
  """solve_generic builds the solver from the hybridization, solves, and returns the self-energy
  in a SolverResults; solve_density does the same and returns the densities only.

  Setup: the hybridization, local Hamiltonian and attractive D0 of _solver(use_D=True) and
  _set_d0 (D0(i nu = 0) = -0.6 in every channel), handed over as functions on the DLR meshes;
  _H_INT; a few Monte Carlo cycles (nothing below depends on the Monte Carlo accuracy: the
  Hartree-Fock self-energy is compared with its closed form on the density matrices the solve
  returned).

  Cases:
    1. solve_generic with D0_iw and h_loc0 as block matrices.
       - The result holds G_iw, Sigma_dynamic, Sigma_HartreeFock, density_matrix and Solver.
       - The solver's G0_iw is (iw - h_loc0 - Delta)^-1 and its D0_iw the one given, to 1e-10.
       - Sigma_HartreeFock is the decoupling of _H_INT with rho[a, b] = <cdag_b c_a>, i.e.
         U rho_bb on the diagonal and -U rho_ab off it for a term U n_a n_b inside a block, plus
         the D0 Hartree field 2 D0(0) N on every diagonal element (N the total density).
    2. solve_generic without D0_iw: the solver has no retarded interaction, and
       Sigma_HartreeFock is the decoupling alone.
    3. solve_density with h_loc0 as an operator: the same G0_iw as case 1; the result holds
       density_matrix and Solver only.
    4. A hybridization on a MeshImFreq raises NotImplementedError.
    5. solve_generic with measure_chiAB_tau, degenerate_blk [[0, 1]] and a symmetrize_func that
       averages the blocks of a group (order dependence: none).
       - Sigma_HartreeFock, Sigma_dynamic and G_iw are equal in the two blocks.
       - The result also holds Pi_iw, W_iw and Chi_iw, 2 x 2 in the orbitals, on the mesh of D0.
       - They obey the Dyson step in the density channel at every frequency, with
         U(nu) = V + 2 D0(nu) built here from _H_INT (V couples orbital i of spin up with
         orbital j of spin down: 3 for (0, 0), -1 for (1, 1)) and the D0 of _boson:
         Pi = Chi (U Chi - 1)^-1 and W = U - U Chi U - V. This pins the factor 2 of D0, the
         orbital mapping and the removal of V; Chi itself is not compared with a reference here.
  """
  reference = _solver(use_D=True)
  _set_d0(reference)
  h = np.array([[0.3, 0.4], [0.4, 0.8]])
  Delta_iw = reference.G0_iw.copy()
  for name, _ in _GF_STRUCT:
    iw = np.array([1j * (2 * w.index + 1) * np.pi / _BETA for w in Delta_iw[name].mesh])
    Delta_iw[name].data[:] = (1.0 / (iw - 0.2))[:, None, None] * np.eye(2)
  params = dict(n_cycles=20, length_cycle=5, n_warmup_cycles=10, n_tau=2001, n_tau_dynamical_interactions=2001,
                alpha_mode="trivial", delta=[0.51, 0.01], n_s=2, random_seed=5, verbosity=0)

  def decoupling(rho_up, rho_down):
    up = np.array([[2.0 * rho_up[1, 1] + 3.0 * rho_down[0, 0], -2.0 * rho_up[0, 1]],
                   [-2.0 * rho_up[1, 0], 2.0 * rho_up[0, 0] - 1.0 * rho_down[1, 1]]])
    down = np.diag([3.0 * rho_up[0, 0], -1.0 * rho_up[1, 1]])
    return up, down

  def hermitian(matrix):
    matrix = np.asarray(matrix, dtype=complex)
    return 0.5 * (matrix + matrix.conj().T)

  results = mt.solve_generic(Delta_iw, [h, h], _H_INT, D0_iw=reference.D0_iw, **params)
  assert set(results.keys()) == {"G_iw", "Sigma_dynamic", "Sigma_HartreeFock", "density_matrix", "Solver"}
  S = results.Solver
  for name, _ in _GF_STRUCT:
    assert np.allclose(S.G0_iw[name].data, reference.G0_iw[name].data, atol=1e-10)
    assert np.allclose(S.D0_iw[name, "down"].data, reference.D0_iw[name, "down"].data, atol=1e-10)
  rho_up, rho_down = hermitian(results.density_matrix[0]), hermitian(results.density_matrix[1])
  total = (np.trace(rho_up) + np.trace(rho_down)).real
  for got, expected in zip(results.Sigma_HartreeFock, decoupling(rho_up, rho_down)):
    assert np.allclose(got, expected + 2.0 * (-0.6) * total * np.eye(2), atol=1e-10)

  results = mt.solve_generic(Delta_iw, [h, h], _H_INT, **params)
  assert not results.Solver.constr_params.use_D
  rho_up, rho_down = hermitian(results.density_matrix[0]), hermitian(results.density_matrix[1])
  for got, expected in zip(results.Sigma_HartreeFock, decoupling(rho_up, rho_down)):
    assert np.allclose(got, expected, atol=1e-10)

  h_op = sum(h[a, b] * c_dag(name, a) * c(name, b) for name, _ in _GF_STRUCT for a in range(2) for b in range(2))
  results = mt.solve_density(Delta_iw, h_op, _H_INT, D0_iw=reference.D0_iw, **params)
  assert set(results.keys()) == {"density_matrix", "Solver"}
  for name, _ in _GF_STRUCT:
    assert np.allclose(results.Solver.G0_iw[name].data, reference.G0_iw[name].data, atol=1e-10)

  mesh = MeshImFreq(beta=_BETA, statistic="Fermion", n_iw=20)
  on_imfreq = BlockGf(name_list=[name for name, _ in _GF_STRUCT],
                      block_list=[Gf(mesh=mesh, target_shape=(2, 2)) for _ in _GF_STRUCT])
  with pytest.raises(NotImplementedError, match="mesh"):
    mt.solve_generic(on_imfreq, [h, h], _H_INT, **params)

  def average(obj, groups):
    if isinstance(obj, list):
      out = [np.array(matrix) for matrix in obj]
      for group in groups:
        mean = np.mean([out[b] for b in group], axis=0)
        for b in group:
          out[b] = mean.copy()
      return out
    out = obj.copy()
    names = [name for name, _ in obj]
    for group in groups:
      mean = np.mean([np.asarray(obj[names[b]].data) for b in group], axis=0)
      for b in group:
        out[names[b]].data[:] = mean
    return out

  results = mt.solve_generic(Delta_iw, [h, h], _H_INT, D0_iw=reference.D0_iw, symmetrize_func=average,
                             degenerate_blk=[[0, 1]], measure_chiAB_tau=True, n_tau_chi2=101, **params)
  assert np.allclose(results.Sigma_HartreeFock[0], results.Sigma_HartreeFock[1], atol=1e-12)
  for key in ("Sigma_dynamic", "G_iw"):
    assert np.allclose(results[key]["up"].data, results[key]["down"].data, atol=1e-12)
  assert {"Pi_iw", "W_iw", "Chi_iw"} <= set(results.keys())
  mesh_b = reference.D0_iw["up", "up"].mesh
  V = np.diag([3.0, -1.0])
  D0 = _boson(reference, -0.3, 1.0)
  for key in ("Pi_iw", "W_iw", "Chi_iw"):
    assert results[key].data.shape == (len(mesh_b), 2, 2)
  for w in range(len(mesh_b)):
    chi = np.asarray(results.Chi_iw.data[w]).real
    U = V + 2.0 * D0[w] * np.ones((2, 2))
    assert np.allclose(chi, chi.T, atol=1e-12)
    assert np.allclose(results.Pi_iw.data[w], chi @ np.linalg.pinv(U @ chi - np.eye(2)), atol=1e-10)
    assert np.allclose(results.W_iw.data[w], U - U @ chi @ U - V, atol=1e-10)


_GF1 = [("up_0", 1), ("down_0", 1)]                                  # one orbital, size-1 blocks
_GF2 = [("up_0", 1), ("up_1", 1), ("down_0", 1), ("down_1", 1)]     # two orbitals, size-1 blocks
_GF2B = [("up", 2), ("down", 2)]                                     # two orbitals, size-2 blocks


def test_build_color_tables():
  """build_color_tables numbers the colours in gf_struct order, the spin by the block name, the
  orbital per spin.

  Setup: _GF2 (colours 0..3 = up_0, up_1, down_0, down_1) and _GF2B (two size-2 blocks).

  Cases:
    1. _GF2: block [0,1,2,3], index in block [0,0,0,0], spin [0,0,1,1], orbital [0,1,0,1].
    2. _GF2B: block [0,0,1,1], index in block [0,1,0,1], spin [0,0,1,1], orbital [0,1,0,1].
  """
  block, index_in_block, spin, orbital = mt.build_color_tables(gf_struct=_GF2)
  assert block.tolist() == [0, 1, 2, 3] and index_in_block.tolist() == [0, 0, 0, 0]
  assert spin.tolist() == [0, 0, 1, 1] and orbital.tolist() == [0, 1, 0, 1]
  block, index_in_block, spin, orbital = mt.build_color_tables(gf_struct=_GF2B)
  assert block.tolist() == [0, 0, 1, 1] and index_in_block.tolist() == [0, 1, 0, 1]
  assert spin.tolist() == [0, 0, 1, 1] and orbital.tolist() == [0, 1, 0, 1]


def test_symmetrize_color_matrix():
  """_symmetrize_color_matrix mixes only the colour pairs of one class (same spin?, same orbital?,
  same block?, indices in the blocks) inside a group of degenerate blocks.

  Setup: _GF2B (size-2 blocks, so index in block, orbital and block are three different things),
  M[c1, c2] = 4 c1 + c2.

  Cases:
    1. One group of both blocks: every class has two pairs, (c1, c2) and its spin partner
       (c1 + 2, c2 + 2) modulo 4: the diagonals [0,0]/[2,2] and [1,1]/[3,3] are averaged
       separately (different indices), [0,1] with [2,3], [0,2] with [2,0] (opposite spins, same
       orbital), [0,3] with [2,1]; pairs of different classes keep different values.
    2. No group: the matrix is returned unchanged, as a copy.
  """
  block, index_in_block, spin, orbital = mt.build_color_tables(gf_struct=_GF2B)
  M = np.arange(16, dtype=float).reshape(4, 4)
  avg = mt._symmetrize_color_matrix(M=M, degenerate_blk=[[0, 1]], block=block, index_in_block=index_in_block,
                                    spin=spin, orbital=orbital)
  for (c1, c2), (d1, d2) in (((0, 0), (2, 2)), ((1, 1), (3, 3)), ((0, 1), (2, 3)), ((1, 0), (3, 2)),
                             ((0, 2), (2, 0)), ((1, 3), (3, 1)), ((0, 3), (2, 1)), ((1, 2), (3, 0))):
    assert avg[c1, c2] == avg[d1, d2] == np.mean([M[c1, c2], M[d1, d2]])
  assert avg[0, 0] != avg[1, 1] and avg[0, 1] != avg[1, 0] and avg[0, 2] != avg[0, 3]
  same = mt._symmetrize_color_matrix(M=M, degenerate_blk=None, block=block, index_in_block=index_in_block,
                                     spin=spin, orbital=orbital)
  assert np.array_equal(same, M) and same is not M


def test_pi_w_from_chi():
  """pi_w_from_chi gives Pi = chi (U chi - 1)^-1 and W = U - U chi U - V over the orbitals, with
  U = V + D(nu) between opposite spins, from the spin-summed, symmetrized connected correlator.

  Setup: colour matrices V of the n_c n_c' coefficients written by hand, D(nu) constant in nu on
  three bosonic points.

  Cases:
    1. One orbital (_GF1, V = 2 between up and down, D = -0.4), chi = c = 0.1 on all four colour
       pairs: Chi = 4c, U = 1.6, Pi = 4c/(1.6 4c - 1), W = 1.6 - 1.6 4c 1.6 - 2 at every nu.
       Scalar algebra only.
    2. Two orbitals (_GF2, V = 2 on the same orbital, 1.5 on every other pair, D = -0.4):
       chi[c1, c2] = A[orb c1, orb c2]/4 + 0.02 (c1 - c2) with A = [[0.1, 0.03], [0.03, 0.08]]; the
       antisymmetric part is removed by the symmetrization, so Chi = A, and Pi, W follow the
       2 x 2 closed forms with U = 1.5 + D off the diagonal and 2 + D on it (solved with
       np.linalg.solve here). Pins the product order and the symmetrization, which a scalar cannot.
    3. Case 2 with degenerate_blk [[0, 1, 2, 3]] (every colour equivalent): Chi becomes the class
       average, diagonal (A00 + A11)/2 and off-diagonal A01, before the Dyson step.
    4. Case 2 with a D that differs between the same-spin and the opposite-spin pairs (-0.4
       opposite, +0.9 same): the result is that of case 2, since only the opposite-spin
       interaction enters the density channel.
  """
  V1 = np.array([[0.0, 2.0], [2.0, 0.0]])
  c = 0.1
  Pi, W, Chi = mt.pi_w_from_chi(chi=np.full((3, 2, 2), c), V=V1, D=np.full((3, 2, 2), -0.4), gf_struct=_GF1,
                                degenerate_blk=None)
  chi_dd, u_full = 4 * c, 2.0 - 0.4
  assert np.allclose(Chi[:, 0, 0], chi_dd)
  assert np.allclose(Pi[:, 0, 0], chi_dd / (u_full * chi_dd - 1.0))
  assert np.allclose(W[:, 0, 0], u_full - u_full * chi_dd * u_full - 2.0)

  U, Up, d = 2.0, 1.5, -0.4
  orbital = np.array([0, 1, 0, 1])
  V2 = np.where(orbital[:, None] == orbital[None, :], U, Up) * (1.0 - np.eye(4))
  A = np.array([[0.1, 0.03], [0.03, 0.08]])
  chi = np.zeros((3, 4, 4))
  for c1 in range(4):
    for c2 in range(4):
      chi[:, c1, c2] = A[orbital[c1], orbital[c2]] / 4 + 0.02 * (c1 - c2)
  Pi, W, Chi = mt.pi_w_from_chi(chi=chi, V=V2, D=np.full((3, 4, 4), d), gf_struct=_GF2, degenerate_blk=None)
  V_dd = np.array([[U, Up], [Up, U]])
  U_dd = V_dd + d
  Pi_exact = np.linalg.solve((U_dd @ A - np.eye(2)).T, A.T).T                      # A (U A - 1)^-1
  W_exact = U_dd - U_dd @ A @ U_dd - V_dd
  for w in range(3):
    assert np.allclose(Chi[w], A) and np.allclose(Pi[w], Pi_exact) and np.allclose(W[w], W_exact)

  Pi3, _, Chi3 = mt.pi_w_from_chi(chi=chi, V=V2, D=np.full((3, 4, 4), d), gf_struct=_GF2,
                                  degenerate_blk=[[0, 1, 2, 3]])
  A_avg = np.array([[0.09, 0.03], [0.03, 0.09]])
  assert np.allclose(Chi3[0], A_avg)
  assert np.allclose(Pi3[0], np.linalg.solve((U_dd @ A_avg - np.eye(2)).T, A_avg.T).T)

  spin = np.array([0, 0, 1, 1])
  D_spin = np.where(spin[:, None] == spin[None, :], 0.9, d)[None].repeat(3, axis=0)
  Pi4, W4, _ = mt.pi_w_from_chi(chi=chi, V=V2, D=D_spin, gf_struct=_GF2, degenerate_blk=None)
  assert np.allclose(Pi4[0], Pi_exact) and np.allclose(W4[0], W_exact)
