"""
CT-INT backend of the impurity-solver interface (coqui.dmft.ctint.ctint_adapter), checked against
the exactly solvable Hubbard–Holstein dimer.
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
from coqui.dmft.solver_api import get_solver_adapter
from coqui.dmft.tests.hubbard_holstein_dimer import DimerParams, DimerED, make_iaft, make_problem

# Monte Carlo budget (n_cycles is the total over ranks; the chiAB measurement dominates the cost, so
# length_cycle is large and the chi grid short: ~27 s per production solve on one rank, expansion
# order ~25, sign 1, with the half-filling shifts: the impurity is half filled) and the tolerances.
# The tolerances are three times the largest deviation over 16 solves at this budget under mpirun
# (4 on one rank, 6 on two, 6 on four; base seeds 11 and 111), where triqs_ctint is not reproducible
# at a fixed seed, so every run is a fresh sample. Largest deviations: density 7.6e-3; |G(iw0)|
# 0.12 %; Sigma_dyn(iw0) 6.7e-3; Sigma_infty 1.5e-4; W 5.1 %; Pi 29 %; the occupations-only density
# against the production one 3.5e-2 (two independent samples). A single python process, in which
# TRIQS runs without MPI, is deterministic; the tolerances are not set by that mode. The Pi deviation is mostly a bias, the plateau subtraction of chiAB(tau): on
# this finite system the connected correlator has not decayed by beta/2, so chi(iv0) is ~8 % low,
# and the Dyson step Pi = chi/(U chi - 1) amplifies that by 1/(1 - U chi) ~ 2.8 (the density route,
# chi - beta n n, was 25 % off the other way: the measured densities' noise times beta). Pi's
# tolerance is therefore loose and pins the sign and magnitude only, while D0 = D/2 and the sign of
# u are pinned by Sigma_dyn, Sigma_infty and W.
_SOLVER = {"n_cycles": 20000, "n_warmup_cycles": 500, "length_cycle": 200, "n_tau_chi2": 201,
           "random_seed": 11, "alpha_mode": "trivial"}
_TOL = {"density": 0.025, "density_occupations_only": 0.1, "g0_rel": 0.005, "sigma0": 0.02,
        "sigma_infty": 5e-4, "w_rel": 0.15, "pi_rel": 0.9}


@pytest.fixture(scope="module")
def dimer():
  params = DimerParams()
  iaft = make_iaft(params, wmax=20.0, eps=1e-10)
  ref = DimerED(params).reference(iaft)
  problem = make_problem(params, iaft, dlr_wmax=20.0, dlr_eps=1e-10, degenerate_blk=((0, 1),))
  return params, iaft, ref, problem


def _i0(wn):
  """Position of the lowest positive frequency."""
  return int(np.argmin(np.where(wn > 0, wn, np.inf)))


def test_ctint_solver_solve(dimer):
  """ctint_adapter.solve reproduces the dimer's exact solution within the Monte Carlo tolerances.

  Setup: the dimer (beta 20, U 2, one retarded pole), degenerate_blk [[0, 1]], the budget _SOLVER.

  Cases (2 depends on the result of 1 for the comparison only):
    1. Production solve: result shapes pass validate(problem); density, |G(iw0)|, Sigma_dyn(iw0),
       Sigma_infty, W(iv0) and W(iv1) agree with ED within _TOL, Pi(iv0) and Pi(iv1) within the
       loose _TOL["pi_rel"] (see the header). This pins D0 = D/2 (a factor 2 shows in Sigma_dyn,
       Sigma_infty and W through the retarded channel), the sign of u (the alpha direction of the
       D0 vertices: a wrong one gives a sign far below 1) and the Hartree-Fock Sigma_infty with
       the polaron shift. The two spin blocks are equal
       (averaged over the degenerate group). Diagnostics carry average_sign and
       average_order; solver_data the four library objects.
    2. Occupations-only solve: no Sigma, Pi None; density within _TOL["density_occupations_only"]
       of case 1's (two independent Monte Carlo samples);
       diagnostics carry average_sign.
    3. An unknown alpha_mode ("library") raises ValueError naming it, before any Monte Carlo;
       get_solver_adapter("ctint") is the adapter module.
  """
  params, iaft, ref, problem = dimer
  result = ctint_adapter.solve(problem, dict(_SOLVER), chkpt=None)
  result.validate(problem)
  assert abs(result.density - ref["occupations"].sum()) < _TOL["density"]
  i0 = _i0(ref["wn_f"])
  for spin, name in enumerate(("up_0", "down_0")):
    g = result.G_iw_data[spin][i0, 0, 0]
    assert abs(abs(g) - abs(ref["G_iw"][i0, spin])) / abs(ref["G_iw"][i0, spin]) < _TOL["g0_rel"]
    assert abs(result.Sigma_iw_data[spin][i0, 0, 0] - ref["Sigma_dyn_iw"][i0, spin]) < _TOL["sigma0"]
    assert abs(result.Sigma_infty[spin][0, 0] - ref["Sigma_infty"][spin]) < _TOL["sigma_infty"]
  assert np.allclose(result.Sigma_iw_data[0], result.Sigma_iw_data[1])
  for key, exact, tol in (("Pi_iw_data", ref["Pi_iw"], _TOL["pi_rel"]), ("W_iw_data", ref["W_iw"], _TOL["w_rel"])):
    got = getattr(result, key)[0][:, 0, 0]
    assert abs(got[0] - exact[0]) / abs(exact[0]) < tol, key
    assert abs(got[1] - exact[1]) / abs(exact[1]) < tol, key
  assert {"average_sign", "average_order"} <= set(result.diagnostics)
  assert abs(result.diagnostics["average_sign"]) > 0.5
  assert set(result.solver_data) == {"M_tau", "G_iw", "density", "chiAB_tau"}

  density = ctint_adapter.solve_occupations(problem, dict(_SOLVER), {}, chkpt=None)
  assert density.occupations_only and density.Pi_iw_data is None
  assert abs(density.density - result.density) < _TOL["density_occupations_only"]
  assert "average_sign" in density.diagnostics

  with pytest.raises(ValueError, match="alpha_mode"):
    ctint_adapter.solve_occupations(problem, dict(_SOLVER, alpha_mode="library"), {}, chkpt=None)
  assert get_solver_adapter("ctint") is ctint_adapter
