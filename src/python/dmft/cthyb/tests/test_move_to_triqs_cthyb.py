"""
Post-processing helpers of coqui.dmft.cthyb.move_to_triqs_cthyb (the Dyson self-energy from an
exact G(tau), the tail-fit window, the density matrix, the density correlator) and the mesh sizes
of the adapter.
Serial: python -m pytest <this file> -v     (from outside the repository)
MPI:    mpirun -n 2 python -m pytest <this file> -v
"""
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("triqs", reason="triqs is required for dmft tests")
pytest.importorskip("coqui._lib.iaft_module", reason="the DLR IAFT binding is required")

from triqs.gfs import Gf, BlockGf, Block2Gf, MeshImFreq, MeshImTime, MeshDLRImFreq, make_gf_from_fourier
import triqs_modest as modest
from triqs.operators import n, c, c_dag
from coqui.dmft.cthyb import move_to_triqs_cthyb as mt
from coqui.dmft.cthyb.move_to_triqs_cthyb import (sigma_from_g_tau, density_from_g_tau, density_matrix_sector_mask,
                                                  g_iw_from_g_tau, resolve_tail_fit_window, chi_from_q_tau)
from coqui.dmft.triqs_utils import problem_to_triqs
from coqui.dmft.tests.hubbard_holstein_dimer import DimerParams, DimerED, make_iaft, make_problem
from coqui.dmft.tests import kanamori_holstein_dimer as kanamori


@pytest.fixture(scope="module")
def dimer():
  """The dimer, its ED reference on the IAFT mesh, its ImpurityProblem and the converted TRIQS inputs."""
  params = DimerParams()
  iaft = make_iaft(params, wmax=20.0, eps=1e-10)
  ed = DimerED(params)
  ref = ed.reference(iaft)
  problem = make_problem(params, iaft, dlr_wmax=20.0, dlr_eps=1e-10, degenerate_blk=((0, 1),))
  inputs = problem_to_triqs(problem)
  return params, ed, ref, problem, inputs


def _dimer_g_tau(ed, params, gf_struct, n_iw, noise=0.0, seed=0):
  """The dimer's exact G(iw) on a uniform mesh of n_iw, Fourier-transformed to G(tau) on 6 n_iw + 1
  points, optionally with white noise of the given amplitude on the tau data (the same on every rank)."""
  names = [name for name, _ in gf_struct]
  mesh = MeshImFreq(beta=params.beta, statistic="Fermion", n_iw=n_iw)
  n_uni = 2 * np.arange(-n_iw, n_iw) + 1
  g_exact = ed.green(n_uni)                                     # (2 n_iw, 2)
  G_iw = BlockGf(mesh=mesh, gf_struct=gf_struct)
  for spin, name in enumerate(names):
    G_iw[name].data[:, 0, 0] = g_exact[:, spin]
  G_tau = BlockGf(name_list=names, block_list=[make_gf_from_fourier(G_iw[name], 6 * n_iw + 1) for name in names])
  if noise:
    rng = np.random.default_rng(seed)
    for _, g in G_tau:
      g.data[:] += noise * rng.standard_normal(g.data.shape)
  return G_tau


def _dimer_delta_iw(params, gf_struct):
  """The dimer's Delta(iw) = V^2 / (iw - eps_b) on the fermionic DLR mesh (w_max 20, eps 1e-10)."""
  names = [name for name, _ in gf_struct]
  mesh_f = MeshDLRImFreq(beta=params.beta, statistic="Fermion", w_max=20.0, eps=1e-10, symmetrize=True)
  idx = np.array([x.index for x in mesh_f])
  delta_iw = BlockGf(name_list=names, block_list=[Gf(mesh=mesh_f, target_shape=(1, 1)) for _ in names])
  for name in names:
    delta_iw[name].data[:, 0, 0] = params.V**2 / (1j * (2 * idx + 1) * np.pi / params.beta - params.eps_b)
  return delta_iw


def test_sigma_from_g_tau(dimer):
  """sigma_from_g_tau reproduces the dimer's self-energy from its exact G(tau), and the tail fit
  replaces the noisy high-frequency Sigma by a fit with Sigma_infty as the known zeroth moment.

  Setup: the dimer's exact G(iw) on a uniform mesh of n_iw = 400 (beta 20), Fourier-transformed to
  G(tau) on 2401 points; Delta(iw) on the DLR mesh; h0 = eps per block; Sigma_infty from ED.

  Cases:
    1. Without a tail fit: Sigma_dyn(iw0) = Sigma(iw0) - Sigma_infty and G(iw0) within 1e-5 of ED (the
       G(iw) -> G(tau) -> G(iw) round trip at n_tau = 6 n_iw + 1 is accurate to 1e-6, measured; the
       tolerance is ten times that); the two spin blocks equal after averaging over degenerate_blk
       [[0, 1]].
    2. With the tail fit (fit_min_w 2.5, fit_max_w 10, fit_max_moment 7, Sigma_infty known): the
       result at iw0 is unchanged within 1e-5 (the window starts far above iw0) and G is the Dyson G
       of the fitted Sigma (G = (G0^-1 - Sigma)^-1 to 1e-12).
    3. White noise of 1e-4 on G(tau): without the fit, Sigma at the top of the mesh is off the exact
       Sigma by more than 1e-2 (the noise is amplified by G^-1 ~ iw); with the fit it is within 2e-3 of
       the exact value at the top of the mesh, and within 1e-3 of Sigma_infty + m1/iw with the exact
       first moment. This is what the fit is for; the clean case 2 cannot see it.
    4. Matrix blocks (reuses the uniform mesh integers of case 3): the two-orbital Kanamori impurity
       with the hopping t = 0.15 and the cross hybridization V_01 = 0.3 and no boson (the Dyson step
       does not see it) in the one-block-per-spin layout (h0, Delta and G all off-diagonal), its
       exact G(iw) on the uniform mesh to G(tau) as in case 1, Delta and h0 from problem_to_triqs;
       without a tail fit, Sigma(iw0) and G(iw0) equal the ED's 2x2 Sigma_iw_full and G_iw_full,
       off-diagonal element included (0.02 in size, so a transposed or dropped index, or a dropped
       off-diagonal h0, would show), within 1e-4 (the round trip of case 1 is 6e-5 on this G,
       measured), and the two spin blocks agree. With the tail fit of case 2 and the ED's (2, 2)
       Sigma_infty_full as the known moment, the fitted Sigma at the top of the mesh equals
       Sigma_infty_full + m1 / iw with the exact first moment from the top of the exact Sigma, to
       1e-3 in every element (the matrix known moment reaches the fit).
  """
  params, ed, ref, problem, inputs = dimer
  gf_struct = problem.gf_struct
  n_iw = 400
  G_tau = _dimer_g_tau(ed, params, gf_struct, n_iw)
  delta_iw = _dimer_delta_iw(params, gf_struct)
  h0_blocks = [np.array([[params.eps]]), np.array([[params.eps]])]
  sigma_inf = np.array(ref["Sigma_infty"], dtype=float)
  sigma_inf_blocks = [np.array([[x]]) for x in sigma_inf]
  i0 = int(np.argmin(np.where(ref["wn_f"] > 0, ref["wn_f"], np.inf)))
  k0 = (int(ref["wn_f"][i0]) - 1) // 2 + n_iw
  Sigma_iw, G_iw, G0_iw = sigma_from_g_tau(G_tau=G_tau, delta_iw=delta_iw, h0_blocks=h0_blocks, sigma_infty_blocks=sigma_inf_blocks,
                                           gf_struct=gf_struct, n_iw=n_iw, degenerate_blk=[[0, 1]], symmetrize_func=modest.symmetrize,
                                           tail_fit_params=None)
  assert abs(Sigma_iw["up_0"].data[k0, 0, 0] - sigma_inf[0] - ref["Sigma_dyn_iw"][i0, 0]) < 1e-5
  assert abs(G_iw["up_0"].data[k0, 0, 0] - ref["G_iw"][i0, 0]) < 1e-5
  assert np.allclose(Sigma_iw["up_0"].data, Sigma_iw["down_0"].data)

  fit = {"fit_min_n": None, "fit_max_n": None, "fit_min_w": 2.5, "fit_max_w": 10.0, "fit_max_moment": 7}
  Sigma_fit, G_fit, G0_fit = sigma_from_g_tau(G_tau=G_tau, delta_iw=delta_iw, h0_blocks=h0_blocks, sigma_infty_blocks=sigma_inf_blocks,
                                              gf_struct=gf_struct, n_iw=n_iw, degenerate_blk=[[0, 1]], symmetrize_func=modest.symmetrize,
                                              tail_fit_params=fit)
  assert abs(Sigma_fit["up_0"].data[k0, 0, 0] - Sigma_iw["up_0"].data[k0, 0, 0]) < 1e-5
  dyson = 1.0 / (1.0 / G0_fit["up_0"].data[:, 0, 0] - Sigma_fit["up_0"].data[:, 0, 0])
  assert np.allclose(G_fit["up_0"].data[:, 0, 0], dyson, atol=1e-12)

  # the exact Sigma on the uniform mesh, for the tail
  n_uni = 2 * np.arange(-n_iw, n_iw) + 1
  iw = 1j * np.pi * n_uni / params.beta
  g0_exact = 1.0 / (iw - params.eps - params.V**2 / (iw - params.eps_b))
  sigma_exact = 1.0 / g0_exact - 1.0 / ed.green(n_uni)[:, 0]
  m1 = ((sigma_exact[-1] - sigma_inf[0]) * iw[-1]).real          # first moment from the exact tail
  G_noisy = _dimer_g_tau(ed, params, gf_struct, n_iw, noise=1e-4, seed=0)
  Sigma_raw, _, _ = sigma_from_g_tau(G_tau=G_noisy, delta_iw=delta_iw, h0_blocks=h0_blocks, sigma_infty_blocks=sigma_inf_blocks,
                                     gf_struct=gf_struct, n_iw=n_iw, degenerate_blk=[[0, 1]], symmetrize_func=modest.symmetrize,
                                     tail_fit_params=None)
  Sigma_fitn, _, _ = sigma_from_g_tau(G_tau=G_noisy, delta_iw=delta_iw, h0_blocks=h0_blocks, sigma_infty_blocks=sigma_inf_blocks,
                                      gf_struct=gf_struct, n_iw=n_iw, degenerate_blk=[[0, 1]], symmetrize_func=modest.symmetrize,
                                      tail_fit_params=fit)
  top = slice(2 * n_iw - 20, 2 * n_iw)
  assert np.abs(Sigma_raw["up_0"].data[top, 0, 0] - sigma_exact[top]).max() > 1e-2
  assert np.abs(Sigma_fitn["up_0"].data[top, 0, 0] - sigma_exact[top]).max() < 2e-3
  assert np.abs(Sigma_fitn["up_0"].data[top, 0, 0] - sigma_inf[0] - m1 / iw[top]).max() < 1e-3

  kp = kanamori.KanamoriParams(t=0.15, V_01=0.3, g=0.0, n_boson=0)
  k_iaft = kanamori.make_iaft(kp, wmax=20.0, eps=1e-10)
  k_ed = kanamori.KanamoriED(kp)
  k_ref = k_ed.reference(k_iaft, n_bose=2)
  k_problem = kanamori.make_problem(kp, k_iaft, dlr_wmax=20.0, dlr_eps=1e-10, degenerate_blk=None,
                                    gf_struct=kanamori.GF_STRUCT_BLOCKS)
  k_inputs = problem_to_triqs(replace(k_problem, h_int="kanamori"))
  k_mesh = MeshImFreq(beta=kp.beta, statistic="Fermion", n_iw=n_iw)
  k_full = k_ed.green_matrix(n_uni)                                 # (2 n_iw, 4, 4) colour matrix
  k_names = [name for name, _ in kanamori.GF_STRUCT_BLOCKS]
  k_G_iw = BlockGf(mesh=k_mesh, gf_struct=kanamori.GF_STRUCT_BLOCKS)
  for spin, name in enumerate(k_names):
    cols = [c for c in range(4) if kanamori.COLOR_SPIN[c] == spin]
    k_G_iw[name].data[:] = k_full[np.ix_(np.arange(2 * n_iw), cols, cols)]
  k_G_tau = BlockGf(name_list=k_names, block_list=[make_gf_from_fourier(k_G_iw[name], 6 * n_iw + 1) for name in k_names])
  k_sigma_inf = [k_ref["Sigma_infty_full"][:2, :2], k_ref["Sigma_infty_full"][2:, 2:]]
  k_i0 = int(np.argmin(np.where(k_ref["wn_f"] > 0, k_ref["wn_f"], np.inf)))
  k_k0 = (int(k_ref["wn_f"][k_i0]) - 1) // 2 + n_iw
  k_Sigma, k_G, _ = sigma_from_g_tau(G_tau=k_G_tau, delta_iw=k_inputs.delta_iw, h0_blocks=k_inputs.h0_blocks,
                                     sigma_infty_blocks=k_sigma_inf, gf_struct=kanamori.GF_STRUCT_BLOCKS,
                                     n_iw=n_iw, degenerate_blk=None, tail_fit_params=None)
  assert abs(k_ref["Sigma_iw_full"][k_i0, 0, 1]) > 0.01
  assert np.abs(k_Sigma["up_0"].data[k_k0] - k_ref["Sigma_iw_full"][k_i0][:2, :2]).max() < 1e-4
  assert np.abs(k_G["up_0"].data[k_k0] - k_ref["G_iw_full"][k_i0][:2, :2]).max() < 1e-4
  assert np.allclose(k_Sigma["up_0"].data, k_Sigma["down_0"].data)
  k_Sigma_fit, _, _ = sigma_from_g_tau(G_tau=k_G_tau, delta_iw=k_inputs.delta_iw, h0_blocks=k_inputs.h0_blocks,
                                       sigma_infty_blocks=k_sigma_inf, gf_struct=kanamori.GF_STRUCT_BLOCKS,
                                       n_iw=n_iw, degenerate_blk=None, tail_fit_params=fit)
  # the exact Sigma of the up block on the uniform mesh: G0^-1 - G^-1 with Delta = V_mat V_mat^T / (iw - eps_b)
  v_mat = np.array([[kp.V, kp.V_01], [kp.V_01, kp.V]])
  k_delta_uni = (v_mat @ v_mat.T)[None] / (iw - kp.eps_b)[:, None, None]
  k_g0_inv = iw[:, None, None] * np.eye(2) - np.asarray(k_inputs.h0_blocks[0])[None] - k_delta_uni
  k_sigma_exact = k_g0_inv - np.linalg.inv(k_full[np.ix_(np.arange(2 * n_iw), [0, 1], [0, 1])])
  k_m1 = ((k_sigma_exact[-1] - k_sigma_inf[0]) * iw[-1]).real
  assert np.abs(k_Sigma_fit["up_0"].data[top] - k_sigma_inf[0][None] - k_m1[None] / iw[top, None, None]).max() < 1e-3


def test_resolve_tail_fit_window():
  """resolve_tail_fit_window converts the Hartree window to mesh indices as TRIQS's tail_fit does,
  n = int(0.5 (w beta / pi - 1)), clipped to the mesh, explicit indices winning.

  Setup: closed forms.

  Cases:
    1. beta 1000, n_iw 1025, window 2.5-10 Ha: fit_min_n 397, fit_max_n clipped to 1025 (TRIQS returns
       NaN beyond the mesh instead of clipping), fit_max_moment passed through.
    2. Explicit fit_min_n 10 / fit_max_n 50 win over the Hartree form.
    3. Neither form given: the default window [0.8 n_iw, n_iw) = [80, 100) at n_iw 100.
    4. A window that starts beyond the mesh (fit_min_w 40 Ha = index 126 at n_iw 100, beta 20) raises
       ValueError naming fit_min; an empty window (fit_min_n 50, fit_max_n 50) raises naming "empty".
  """
  win = resolve_tail_fit_window(tail_fit_params={"fit_min_w": 2.5, "fit_max_w": 10.0, "fit_min_n": None,
                                                 "fit_max_n": None, "fit_max_moment": 7}, beta=1000.0, n_iw=1025)
  assert (win["fit_min_n"], win["fit_max_n"], win["fit_max_moment"]) == (397, 1025, 7)
  win = resolve_tail_fit_window(tail_fit_params={"fit_min_w": 2.5, "fit_max_w": 10.0, "fit_min_n": 10,
                                                 "fit_max_n": 50, "fit_max_moment": 3}, beta=1000.0, n_iw=1025)
  assert (win["fit_min_n"], win["fit_max_n"]) == (10, 50)
  win = resolve_tail_fit_window(tail_fit_params={"fit_min_w": None, "fit_max_w": None, "fit_min_n": None,
                                                 "fit_max_n": None, "fit_max_moment": 7}, beta=20.0, n_iw=100)
  assert (win["fit_min_n"], win["fit_max_n"]) == (80, 100)
  with pytest.raises(ValueError, match="fit_min"):
    resolve_tail_fit_window(tail_fit_params={"fit_min_w": 40.0, "fit_max_w": 60.0, "fit_min_n": None,
                                             "fit_max_n": None, "fit_max_moment": 7}, beta=20.0, n_iw=100)
  with pytest.raises(ValueError, match="empty"):
    resolve_tail_fit_window(tail_fit_params={"fit_min_w": None, "fit_max_w": None, "fit_min_n": 50,
                                             "fit_max_n": 50, "fit_max_moment": 7}, beta=20.0, n_iw=100)


def test_g_iw_from_g_tau():
  """g_iw_from_g_tau recovers G(iw) of a matrix block from G(tau) over the whole uniform mesh.

  Setup: the two-orbital Kanamori impurity with t = 0.15, V_01 = 0.3 and no boson in the
  one-block-per-spin layout; its exact G(iw) on a uniform mesh of n_iw = 400 (beta 20)
  Fourier-transformed to G(tau) on 6 n_iw + 1 points.

  Cases:
    1. Without degenerate blocks: every element of the up block within 1e-4 of the exact G(iw) at
       every frequency of the mesh (measured 8e-6; the 1/iw moment of a matrix block is the
       identity, and a wrong moment shows at the top of the mesh, 1.5e-3, not at iw0); the down
       block equal to the exact down block likewise.
    2. With degenerate_blk [[0, 1]]: the two blocks equal (the problem is spin-symmetric, so the
       average changes nothing beyond 1e-12).
  """
  kp = kanamori.KanamoriParams(t=0.15, V_01=0.3, g=0.0, n_boson=0)
  ed = kanamori.KanamoriED(kp)
  n_iw = 400
  n_uni = 2 * np.arange(-n_iw, n_iw) + 1
  full = ed.green_matrix(n_uni)
  names = [name for name, _ in kanamori.GF_STRUCT_BLOCKS]
  G_iw = BlockGf(mesh=MeshImFreq(beta=kp.beta, statistic="Fermion", n_iw=n_iw), gf_struct=kanamori.GF_STRUCT_BLOCKS)
  exact = {}
  for spin, name in enumerate(names):
    cols = [c for c in range(4) if kanamori.COLOR_SPIN[c] == spin]
    exact[name] = full[np.ix_(np.arange(2 * n_iw), cols, cols)]
    G_iw[name].data[:] = exact[name]
  G_tau = BlockGf(name_list=names, block_list=[make_gf_from_fourier(G_iw[name], 6 * n_iw + 1) for name in names])
  back = g_iw_from_g_tau(G_tau=G_tau, gf_struct=kanamori.GF_STRUCT_BLOCKS, n_iw=n_iw, degenerate_blk=None)
  for name in names:
    assert np.abs(back[name].data - exact[name]).max() < 1e-4
  averaged = g_iw_from_g_tau(G_tau=G_tau, gf_struct=kanamori.GF_STRUCT_BLOCKS, n_iw=n_iw, degenerate_blk=[[0, 1]], symmetrize_func=modest.symmetrize)
  assert np.abs(averaged["up_0"].data - averaged["down_0"].data).max() < 1e-12


def test_density_matrix_sector_mask():
  """density_matrix_sector_mask marks the elements <c+_a c_a'> of a block that c+_a c_a' keeps inside
  every symmetry sector of h_loc, which are the ones the solver's density matrix holds.

  Setup: the two-orbital Kanamori impurity (no boson) in the one-block-per-spin layout, h_loc =
  h0 + h_int from problem_to_triqs diagonalized with triqs.atom_diag.AtomDiag on the block's
  operators.

  Cases:
    1. h0 diagonal (t = 0): the Kanamori atom conserves the orbital occupations modulo the pair
       hopping, so c+_0 c_1 changes sector; the mask is the identity in both blocks.
    2. h0 with the inter-orbital hopping t = 0.15: every element is within the sectors; the mask is
       all True.
  """
  from triqs.atom_diag import AtomDiag
  fops = [(name, i) for name, size in kanamori.GF_STRUCT_BLOCKS for i in range(size)]
  for t, expected in ((0.0, np.eye(2, dtype=bool)), (0.15, np.ones((2, 2), dtype=bool))):
    kp = kanamori.KanamoriParams(t=t, g=0.0, n_boson=0)
    iaft = kanamori.make_iaft(kp, wmax=20.0, eps=1e-10)
    problem = kanamori.make_problem(kp, iaft, dlr_wmax=20.0, dlr_eps=1e-10, degenerate_blk=None,
                                    gf_struct=kanamori.GF_STRUCT_BLOCKS)
    inputs = problem_to_triqs(replace(problem, h_int="kanamori"))
    h_loc_diag = AtomDiag(inputs.h_int + inputs.h0_op, fops)
    mask = density_matrix_sector_mask(h_loc_diag=h_loc_diag, gf_struct=kanamori.GF_STRUCT_BLOCKS)
    assert len(mask) == 2
    for blk in mask:
      assert np.array_equal(blk, expected), (t, blk)


def test_density_from_g_tau():
  """density_from_g_tau recovers G(tau = 0-) = <c+_a' c_a> of a matrix block from a noisy G(tau) on a
  uniform grid.

  Setup: the two-orbital Kanamori impurity with V_01 = 0.3 and no boson in the one-block-per-spin
  layout; its exact G(iw) on a uniform mesh of n_iw = 400 (beta 20) Fourier-transformed to G(tau) on
  10001 points; the ED density matrix as the reference (rho_01 = 1.1e-3, rho_00 = 0.493).

  Cases:
    1. Exact G(tau): every element of both blocks within 1e-5 of the ED density matrix (the DLR fit
       at w_max 20, eps 1e-10 is exact to the Fourier round trip, measured 1e-7).
    2. White noise of 1e-3 on G(tau): every element within 2e-3 (measured up to 1.4e-3 over the two
       blocks with this seed; the last grid point alone is off by 1.6e-3 and a tail fit of G(iw) by
       more than 1). The off-diagonal element, 1.1e-3, is below this noise and is resolved by case 1
       only.
  """
  kp = kanamori.KanamoriParams(V_01=0.3, g=0.0, n_boson=0)
  ed = kanamori.KanamoriED(kp)
  n_iw = 400
  n_uni = 2 * np.arange(-n_iw, n_iw) + 1
  full = ed.green_matrix(n_uni)
  rho_ed = ed.density_matrix()
  names = [name for name, _ in kanamori.GF_STRUCT_BLOCKS]
  G_iw = BlockGf(mesh=MeshImFreq(beta=kp.beta, statistic="Fermion", n_iw=n_iw), gf_struct=kanamori.GF_STRUCT_BLOCKS)
  for spin, name in enumerate(names):
    cols = [c for c in range(4) if kanamori.COLOR_SPIN[c] == spin]
    G_iw[name].data[:] = full[np.ix_(np.arange(2 * n_iw), cols, cols)]
  G_tau = BlockGf(name_list=names, block_list=[make_gf_from_fourier(G_iw[name], 10001) for name in names])
  rho = density_from_g_tau(G_tau=G_tau, gf_struct=kanamori.GF_STRUCT_BLOCKS, dlr_wmax=20.0, dlr_eps=1e-10)
  assert np.abs(rho[0] - rho_ed[:2, :2]).max() < 1e-5
  assert np.abs(rho[1] - rho_ed[2:, 2:]).max() < 1e-5
  rng = np.random.default_rng(1)
  for _, g in G_tau:
    g.data[:] += 1e-3 * rng.standard_normal(g.data.shape)
  rho_n = density_from_g_tau(G_tau=G_tau, gf_struct=kanamori.GF_STRUCT_BLOCKS, dlr_wmax=20.0, dlr_eps=1e-10)
  assert np.abs(rho_n[0] - rho_ed[:2, :2]).max() < 2e-3
  assert np.abs(rho_n[1] - rho_ed[2:, 2:]).max() < 2e-3


def test_chi_from_q_tau():
  """chi_from_q_tau subtracts the plateau of the measured Q(tau), fits the connected part within what the
  tau grid resolves and evaluates it at the bosonic IAFT integers.

  Setup: beta 20, two colours; Q_ab(tau) = n^2 + a cosh(w (tau - beta/2)) / sinh(w beta / 2) with
  n^2 = 0.36, a = 0.1, w = 2, the same for every pair, on a uniform grid of 2001 points.

  Cases:
    1. At nu = 0, 2, 4 (integers 0, 2, 4) every pair equals the single-pole transform 2 a w / (w^2 + nu^2)
       to 1e-4 (the plateau of the cosh over the middle half of tau is 1e-5 of its peak at w = 2 and
       enters nu = 0 alone, times beta); the returned w_max is min(dlr_wmax, pi / (4 dtau)) = 20 here.
    2. One block of size 2 with the amplitude a (1 + 0.1 (2 i1 + i2)) per entry: chi_c[:, i1, i2] equals
       that entry's transform to 1e-4 (a swapped or dropped inner index would pick the wrong amplitude).
  """
  beta, nsq, a, w = 20.0, 0.36, 0.1, 2.0
  gf_struct = [("up_0", 1), ("down_0", 1)]
  names = [name for name, _ in gf_struct]
  mesh = MeshImTime(beta=beta, statistic="Boson", n_tau=2001)
  tau = np.array([float(t) for t in mesh])
  blocks = []
  for _ in names:
    row = []
    for _ in names:
      q = Gf(mesh=mesh, target_shape=(1, 1))
      q.data[:, 0, 0] = nsq + a * np.cosh(w * (tau - beta / 2)) / np.sinh(w * beta / 2)
      row.append(q)
    blocks.append(row)
  Q_tau = Block2Gf(names, names, blocks)
  wn_b = np.array([0, 2, 4])
  chi_c, w_max_fit = chi_from_q_tau(Q_tau=Q_tau, gf_struct=gf_struct, wn_b=wn_b, beta=beta, dlr_wmax=20.0,
                                    dlr_eps=1e-10)
  nu = np.pi * wn_b / beta
  exact = 2 * a * w / (w**2 + nu**2)
  assert chi_c.shape == (3, 2, 2)
  for c1 in range(2):
    for c2 in range(2):
      assert np.allclose(chi_c[:, c1, c2], exact, atol=1e-4)
  assert w_max_fit == min(20.0, np.pi / (4 * beta / 2000))

  q = Gf(mesh=mesh, target_shape=(2, 2))
  for i1 in range(2):
    for i2 in range(2):
      q.data[:, i1, i2] = nsq + a * (1.0 + 0.1 * (2 * i1 + i2)) * np.cosh(w * (tau - beta / 2)) / np.sinh(w * beta / 2)
  Q_blk = Block2Gf(["up_0"], ["up_0"], [[q]])
  chi_blk, _ = chi_from_q_tau(Q_tau=Q_blk, gf_struct=[("up_0", 2)], wn_b=wn_b, beta=beta, dlr_wmax=20.0,
                              dlr_eps=1e-10)
  assert chi_blk.shape == (3, 2, 2)
  for i1 in range(2):
    for i2 in range(2):
      assert np.allclose(chi_blk[:, i1, i2], exact * (1.0 + 0.1 * (2 * i1 + i2)), atol=1e-4)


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


def test_density_density_matrix():
  """_density_density_matrix extracts the coefficients of the n_c1 n_c2 terms of h_int as a
  symmetric colour matrix and leaves the other terms out.

  Setup: _GF2B; h_int = 2 n_up0 n_dn0 + 1.5 n_up0 n_up1 - 0.7 n_up1 n_dn1 plus a spin-flip term
  cdag_up0 cdag_dn1 c_dn0 c_up1 (not density-density).

  Cases:
    1. V[0, 2] = V[2, 0] = 2, V[0, 1] = V[1, 0] = 1.5, V[1, 3] = V[3, 1] = -0.7, every other
       entry 0: each coefficient once in each of the two symmetric entries, with its sign, and
       nothing from the spin-flip term.
  """
  h_int = (2.0 * n("up", 0) * n("down", 0) + 1.5 * n("up", 0) * n("up", 1) - 0.7 * n("up", 1) * n("down", 1)
           + 0.3 * c_dag("up", 0) * c_dag("down", 1) * c("down", 0) * c("up", 1))
  V = mt._density_density_matrix(h_int=h_int, gf_struct=_GF2B)
  expected = np.zeros((4, 4))
  expected[0, 2] = expected[2, 0] = 2.0
  expected[0, 1] = expected[1, 0] = 1.5
  expected[1, 3] = expected[3, 1] = -0.7
  assert np.allclose(V, expected)


def test_sigma_hartree_fock():
  """sigma_hartree_fock is the Hartree-Fock decoupling of h_int with the block density matrices,
  rho[a, b] = <cdag_b c_a>, plus the static Hartree field of D0 on the diagonal.

  Setup: closed forms. D0 is a Block2Gf on the bosonic DLR mesh (beta 10, w_max 10) with one pole,
  D0_c1c2(i nu) = d[c1, c2] / (1 + nu^2), so that D0(0) = d, a different value for every ordered
  pair of colours.

  Cases:
    1. Cross-block term U n_up n_dn (U = 2) on _GF1 with rho_up = 0.3, rho_dn = 0.7, no D0:
       U n of the other spin, i.e. 1.4 for up and 0.6 for down. Only the Hartree terms are live:
       the Fock contractions vanish across blocks.
    2. Case 1 with d = [[-0.4, 0.1], [0.25, -0.3]]: the field sum_c2 d[c1, c2] n_c2 is added,
       -0.4 0.3 + 0.1 0.7 for up and 0.25 0.3 - 0.3 0.7 for down, to 1e-6 (the DLR evaluation of
       D0 at nu = 0). The asymmetric d pins the index order.
    3. Intra-block term U' n_0 n_1 (U' = 1.5) in the size-2 "up" block of _GF2B with an
       asymmetric rho_up = [[0.3, 0.1], [0.2, 0.4]], no D0: Hartree U' rho[1,1] and U' rho[0,0]
       on the diagonal, Fock -U' rho[0,1] at [0,1] and -U' rho[1,0] at [1,0]; the "down" block is
       zero. Pins the Fock sign and the transposition convention of rho.
    4. A term that is not of the form cdag cdag c c raises ValueError.
  """
  h_int = 2.0 * n("up_0", 0) * n("down_0", 0)
  rho = [np.array([[0.3]], dtype=complex), np.array([[0.7]], dtype=complex)]
  sigma = mt.sigma_hartree_fock(rho=rho, h_int=h_int, gf_struct=_GF1, D0_iw=None)
  assert np.allclose(sigma[0], [[1.4]]) and np.allclose(sigma[1], [[0.6]])

  beta = 10.0
  mesh_b = MeshDLRImFreq(beta=beta, statistic="Boson", w_max=10.0, eps=1e-10, symmetrize=True)
  nu = np.array([2 * iw.index * np.pi / beta for iw in mesh_b])
  d = np.array([[-0.4, 0.1], [0.25, -0.3]])
  names = [name for name, _ in _GF1]
  D0_iw = Block2Gf(names, names, [[Gf(mesh=mesh_b, target_shape=(1, 1)) for _ in names] for _ in names])
  for c1, name1 in enumerate(names):
    for c2, name2 in enumerate(names):
      D0_iw[name1, name2].data[:, 0, 0] = d[c1, c2] / (1.0 + nu**2)
  sigma = mt.sigma_hartree_fock(rho=rho, h_int=h_int, gf_struct=_GF1, D0_iw=D0_iw)
  assert abs(sigma[0][0, 0] - (1.4 - 0.4 * 0.3 + 0.1 * 0.7)) < 1e-6
  assert abs(sigma[1][0, 0] - (0.6 + 0.25 * 0.3 - 0.3 * 0.7)) < 1e-6

  up = 1.5 * n("up", 0) * n("up", 1)
  rho2 = [np.array([[0.3, 0.1], [0.2, 0.4]], dtype=complex), np.zeros((2, 2), dtype=complex)]
  sigma2 = mt.sigma_hartree_fock(rho=rho2, h_int=up, gf_struct=_GF2B, D0_iw=None)
  assert np.allclose(sigma2[0], 1.5 * np.array([[0.4, -0.1], [-0.2, 0.3]]))
  assert np.allclose(sigma2[1], 0.0)

  with pytest.raises(ValueError, match="cdag cdag c c"):
    mt.sigma_hartree_fock(rho=rho, h_int=n("up_0", 0), gf_struct=_GF1, D0_iw=None)


def test_connected_by_plateau():
  """connected_by_plateau subtracts the mean over the middle half of tau.

  Setup: a tau array of 8 points whose middle half is the constant 0.21 and whose ends are 0.5.

  Cases:
    1. The plateau is 0.21; the connected part is 0.29 at the ends and 0 in the middle.
  """
  q = np.full((8, 1, 1), 0.5)
  q[2:6] = 0.21
  conn, plateau = mt.connected_by_plateau(Q_tau=q, beta=10.0)
  assert np.allclose(plateau, 0.21) and np.allclose(conn[0], 0.29) and np.allclose(conn[3], 0.0)


def test_fit_tau_correlator():
  """fit_tau_correlator limits the DLR cutoff to what the tau grid resolves, w_max = min(dlr_wmax,
  pi / (4 dtau)), and returns the fit of the correlator at that cutoff.

  Setup: beta 20, a single-pole bosonic correlator a cosh(w (tau - beta/2)) / sinh(w beta / 2) with
  a = 0.1, w = 2 (transform 2 a w / (w^2 + nu^2)), on 201 uniform points (dtau = 0.1, cap 7.85).

  Cases:
    1. dlr_wmax 20: the cap binds, the returned w_max is pi / (4 dtau), and the fit still
       reproduces the pole at nu = 0 and nu = 2 pi / beta to 1e-6 (w = 2 is well inside the cap).
    2. dlr_wmax 5: below the cap, the returned w_max is dlr_wmax.
  """
  beta, a, w = 20.0, 0.1, 2.0
  mesh = MeshImTime(beta=beta, statistic="Boson", n_tau=201)
  tau = np.array([float(t) for t in mesh])
  q = Gf(mesh=mesh, target_shape=(1, 1))
  q.data[:, 0, 0] = a * np.cosh(w * (tau - beta / 2)) / np.sinh(w * beta / 2)
  dtau = beta / 200
  q_dlr, w_max = mt.fit_tau_correlator(g_tau=q, dlr_wmax=20.0, dlr_eps=1e-10)
  assert w_max == np.pi / (4 * dtau)
  got = mt._at_matsubara(g_dlr=q_dlr, indices=np.array([0, 1]), beta=beta, statistic="Boson")[:, 0, 0].real
  nu = 2 * np.pi * np.array([0, 1]) / beta
  assert np.allclose(got, 2 * a * w / (w**2 + nu**2), atol=1e-6)
  _, w_max5 = mt.fit_tau_correlator(g_tau=q, dlr_wmax=5.0, dlr_eps=1e-10)
  assert w_max5 == 5.0
