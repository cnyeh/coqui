"""
The alpha keys of the CT-INT backend (coqui.dmft.ctint.ctint_adapter): alpha_mode "automatic" and
"trivial", delta and an explicit alpha, checked against the exactly solvable two-orbital impurity
with almost empty orbitals.
Serial: python -m pytest <this file> -v     (from outside the repository)
MPI:    mpirun -n 2 python -m pytest <this file> -v
"""
import numpy as np
import pytest

pytest.importorskip("triqs", reason="triqs is required for dmft tests")
pytest.importorskip("triqs_ctint", reason="triqs_ctint is required for this backend")
pytest.importorskip("coqui._lib.iaft_module", reason="the DLR IAFT binding is required")

from triqs.utility import mpi
from coqui.dmft.ctint import ctint_adapter
from coqui.dmft.triqs_utils import problem_to_triqs
from coqui.dmft.tests.kanamori_holstein_dimer import (KanamoriParams, KanamoriED, make_iaft, make_problem,
                                                      GF_STRUCT_BLOCKS, COLOR_SPIN)

# Monte Carlo budget (n_cycles is the total over ranks) and the tolerances. Measured once on 4 ranks
# at this budget over the base seeds 11 and 111, both modes: density off by up to 1.6e-3;
# |G_00(iw0)| by up to 0.16 %; G_01(iw0) = 0.20 by up to 8e-4; Sigma_dyn_00(iw0) by up to 2.9e-3;
# Sigma_dyn_01(iw0) = 0.0053 by up to 3.0e-3; Sigma_infty_00 = 0.049 by up to 5e-4; Sigma_infty_01 =
# 0.014 by up to 2.1e-4; W within 0.9 % at iv1 but 12 % at iv0 and Pi 50 % at iv0 (the plateau bias
# of the connected chiAB on an almost empty impurity; W(iv0) is bounded, Pi checked for shape).
# triqs_ctint is not reproducible at a fixed seed (two runs of the same seed on 2 ranks differ at
# the level of the seed spread), so every run is a fresh sample: the tolerances are three times the
# largest deviation over the samples. The efficiency difference is the point of the modes: at the
# occupation 0.032 the shifts of "trivial" give expansion order 17.5 and ~18 s per solve on 4 ranks,
# those of "automatic" order 0.17, sign 0.98 and ~5 s. The samples were taken without a width on
# the cross entries; the default widths (0.02 and 0.01) move the sign and the order of this model
# by less than the seed spread. density_n_s_1 is for the occupations-only solve (5 % of the
# cycles): over five base seeds the density was off by up to 2.5e-3 on one rank and 5.5e-4 on two,
# the same as with two auxiliary spins (2.5e-3 and 9.4e-4).
_SOLVER = {"n_cycles": 20000, "n_warmup_cycles": 500, "length_cycle": 200, "n_tau_chi2": 201,
           "random_seed": 11}
_TOL = {"density": 6e-3, "g00_rel": 6e-3, "g01": 3e-3, "sigma00": 1.5e-2, "sigma01": 1e-2,
        "sigma_infty00": 2e-3, "sigma_infty01": 8e-4, "w1_rel": 0.05, "w0_rel": 0.3,
        "density_n_s_1": 8e-3}


def _i0(wn):
  """Position of the lowest positive frequency."""
  return int(np.argmin(np.where(wn > 0, wn, np.inf)))


def _compare(result, ref, i0):
  """The agreement of one production result with the ED reference on the up block."""
  up = [c for c in range(4) if COLOR_SPIN[c] == 0]
  g_ex = ref["G_iw_full"][i0][np.ix_(up, up)]
  sigma_ex = ref["Sigma_dyn_iw_full"][i0][np.ix_(up, up)]
  sigma_infty_ex = ref["Sigma_infty_full"][np.ix_(up, up)]
  assert abs(result.density - ref["occupations"].sum()) < _TOL["density"]
  g = result.G_iw_data[0][i0]
  assert abs(abs(g[0, 0]) - abs(g_ex[0, 0])) / abs(g_ex[0, 0]) < _TOL["g00_rel"]
  assert abs(g[0, 1] - g_ex[0, 1]) < _TOL["g01"]
  sigma = result.Sigma_iw_data[0][i0]
  assert abs(sigma[0, 0] - sigma_ex[0, 0]) < _TOL["sigma00"]
  assert abs(sigma[0, 1] - sigma_ex[0, 1]) < _TOL["sigma01"]
  sigma_infty = result.Sigma_infty[0]
  assert abs(sigma_infty[0, 0] - sigma_infty_ex[0, 0]) < _TOL["sigma_infty00"]
  assert abs(sigma_infty[0, 1] - sigma_infty_ex[0, 1]) < _TOL["sigma_infty01"]
  w = result.W_iw_data[0]
  assert np.abs(w[1] - ref["W_iw"][1]).max() / np.abs(ref["W_iw"][1]).max() < _TOL["w1_rel"]
  assert np.abs(w[0] - ref["W_iw"][0]).max() / np.abs(ref["W_iw"][0]).max() < _TOL["w0_rel"]
  assert result.Pi_iw_data[0].shape == w.shape and np.isfinite(result.Pi_iw_data[0]).all()


def test_ctint_alpha_modes():
  """ctint_adapter.solve reproduces the exact solution with either alpha_mode: "automatic" (the
  default) centres the shifts on the Hartree-Fock reference of the impurity, at a far lower
  expansion order for almost empty orbitals than "trivial"; delta sets the two half-widths and
  alpha replaces the construction.

  Setup: the two-orbital impurity (beta 20, U 1, U' 0.5, J 0, g 0.3, V 1, t 0.15, V_01 0.15) in
  the layout GF_STRUCT_BLOCKS with degenerate_blk [[0, 1]], so every block has an off-diagonal
  density; eps = 3.5 (every colour holds 0.032 electrons); the budget _SOLVER.

  Cases (2 compares its expansion order with 1):
    1. No alpha_mode key: validate(problem); every quantity within _TOL of ED (_compare); the
       diagnostics hold alpha_delta [0.02, 0.02], alpha_n_s 2, average_order below 1 and
       average_sign above 0.9.
    2. alpha_mode "trivial" on the same problem: the same agreement with ED (the alpha is
       compensated exactly, so the shifts move the cost only) at an average_order above 10;
       alpha_delta [0.51, 0.01].
    3. delta with three components raises ValueError naming delta, before any Monte Carlo.
    4. An explicit alpha, occupations-only solve: every diagonal shift at 0.4 -+ 0.61 (outside
       [0, 1]; opposite directions on the static vertices, all repulsive here, the same direction
       on the retarded ones), no cross entries. The diagnostics hold no alpha_delta, alpha_n_s 2
       and an average_sign above 0.9 (shifts outside [0, 1] are sign-definite). A
       tensor with one vertex too many is rejected by triqs_ctint (RuntimeError naming the shape).
    5. n_s: 1 with "automatic", occupations-only solve: alpha_n_s 1, the density within
       _TOL["density_n_s_1"] of ED (the shifts of one auxiliary spin are still compensated
       exactly, on a reference displaced from the Hartree-Fock one); n_s 1 with "trivial" and
       n_s 3 are refused by the construction (AssertionError, as in triqs_ctint), before any
       Monte Carlo.
  """
  params = KanamoriParams(U=1.0, Uprime=0.5, J=0.0, g=0.3, eps=3.5, t=0.15, V_01=0.15)
  iaft = make_iaft(params, wmax=20.0, eps=1e-10)
  ref = KanamoriED(params).reference(iaft, n_bose=2)
  problem = make_problem(params, iaft, dlr_wmax=20.0, dlr_eps=1e-10, degenerate_blk=((0, 1),),
                         gf_struct=GF_STRUCT_BLOCKS)
  i0 = _i0(ref["wn_f"])
  assert np.all(ref["occupations"] < 0.05)

  occupation = ctint_adapter.solve(
    problem, dict(_SOLVER), chkpt=None)
  occupation.validate(problem)
  _compare(occupation, ref, i0)
  d = occupation.diagnostics
  assert np.allclose(d["alpha_delta"], [0.02, 0.02]) and d["alpha_n_s"] == 2
  assert d["average_order"] < 1.0 and d["average_sign"] > 0.9

  trivial = ctint_adapter.solve(
    problem, dict(_SOLVER, alpha_mode="trivial"), chkpt=None)
  _compare(trivial, ref, i0)
  d = trivial.diagnostics
  assert d["average_order"] > 10.0
  assert np.allclose(d["alpha_delta"], [0.51, 0.01])

  with pytest.raises(ValueError, match="delta"):
    ctint_adapter.solve_occupations(problem, dict(_SOLVER, delta=[0.1, 0.1, 0.1]), {}, chkpt=None)

  inputs = problem_to_triqs(problem)
  n_terms = len(list(inputs.h_int))
  n_d0 = sum(size for _, size in GF_STRUCT_BLOCKS)**2
  assert all(np.real(coef) > 0 for _, coef in inputs.h_int)
  alpha = np.zeros((n_terms + n_d0, 2, 2, 2))
  for s, sgn in enumerate((1.0, -1.0)):
    alpha[:n_terms, 0, 0, s] = 0.4 - sgn * 0.61
    alpha[:n_terms, 1, 1, s] = 0.4 + sgn * 0.61
    alpha[n_terms:, 0, 0, s] = 0.4 + sgn * 0.61
    alpha[n_terms:, 1, 1, s] = 0.4 + sgn * 0.61
  given = ctint_adapter.solve_occupations(
    problem, dict(_SOLVER, alpha=alpha), {}, chkpt=None)
  d = given.diagnostics
  assert "alpha_delta" not in d and d["alpha_n_s"] == 2 and d["average_sign"] > 0.9
  with pytest.raises(RuntimeError, match="Alpha tensor shape"):
    ctint_adapter.solve_occupations(
      problem, dict(_SOLVER, alpha=np.zeros((n_terms + n_d0 + 1, 2, 2, 2))), {}, chkpt=None)

  single = ctint_adapter.solve_occupations(
    problem, dict(_SOLVER, n_s=1), {}, chkpt=None)
  assert single.diagnostics["alpha_n_s"] == 1
  assert abs(single.density - ref["occupations"].sum()) < _TOL["density_n_s_1"]
  for bad in (dict(alpha_mode="trivial", n_s=1), dict(n_s=3)):
    with pytest.raises(AssertionError):
      ctint_adapter.solve_occupations(problem, dict(_SOLVER, **bad), {}, chkpt=None)
