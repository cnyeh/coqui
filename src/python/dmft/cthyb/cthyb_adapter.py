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
"""
Solver adapter of TRIQS/cthyb: the CoQuí side of the library (``solver.type = "cthyb"``).
"""
import numpy as np
import triqs.utility.mpi as mpi
import triqs_modest as modest

from coqui.dmft.io import redirect_solver_output
from coqui.dmft.solver_api import ImpurityResult
from coqui.dmft.triqs_utils import problem_to_triqs
from coqui.dmft import qmc_postproc as postproc
from coqui.dmft.cthyb import move_to_triqs_cthyb as mt

def solve(problem, solver_params, *, chkpt=None, solver_output=None):
  """
  Solve one impurity problem with TRIQS/cthyb. Collective over the MPI ranks.

  Parameters
  ----------
  problem : ImpurityProblem
  solver_params : dict
      The ``solver`` table of the impurity block without its ``type``: the parameters of
      ``triqs_cthyb.Solver.solve`` and of its constructor, and the tail-fit window
      (``perform_tail_fit``, ``fit_min_w``, ``fit_max_w``, ``fit_max_moment``). ``n_cycles`` is
      the total over the MPI ranks.
  chkpt : dict or None, optional
      Not used.
  solver_output : str or None, optional
      File the console output of the library is appended to; ``None`` leaves it on the console.

  Returns
  -------
  ImpurityResult
      With the self-energy, the Green's function, the polarization and the screened interaction.
  """
  return _solve(problem, solver_params, None, solver_output)


def solve_occupations(problem, solver_params, search_params, *, chkpt=None, solver_output=None):
  """
  Solve one impurity problem with TRIQS/cthyb for the occupations only, as the impurity
  chemical-potential search needs it. Collective over the MPI ranks.

  Parameters
  ----------
  problem : ImpurityProblem
  solver_params : dict
      As in ``solve``.
  search_params : dict
      The ``solver_chemical_potential`` table of the impurity block: the parameters that
      differ from ``solver_params``. Without ``n_cycles`` there, 5 % of the cycles are used.
  chkpt, solver_output
      As in ``solve``.

  Returns
  -------
  ImpurityResult
      With the occupations, the density and the diagnostics.
  """
  return _solve(problem, solver_params, search_params, solver_output)


def _solve(problem, solver_params, search_params, solver_output):
  """
  Convert the problem to TRIQS containers, set the parameters, and call
  ``move_to_triqs_cthyb.solve_generic`` (``solve_density`` for an occupations-only solve).

  Defaults where the tables are silent: the tail fit is on, over 2.5 to 10 Ha with
  ``fit_max_moment = 7``; ``n_iw`` is 1.4 times the largest index of the fermionic DLR mesh, or
  the upper end of the tail-fit window if that is higher, and never below the DLR range;
  ``n_tau`` is
  ``max(10001, 6 n_iw + 1)``; ``n_tau_bosonic`` is ``max(100001, 2 beta dlr_wmax + 1)``;
  ``dyn_n_l`` is 300.

  Parameters
  ----------
  problem, solver_params, solver_output
      As in ``solve``.
  search_params : dict or None
      ``None`` for a production solve; otherwise as in ``solve_occupations``.

  Returns
  -------
  ImpurityResult
  """
  occupations_only = search_params is not None
  gf_struct, beta = problem.gf_struct, problem.beta
  triqs_problem = problem_to_triqs(problem)

  params = dict(solver_params)
  if occupations_only:
    params = {**params, "n_cycles": int(0.05 * params["n_cycles"]), "verbosity": 0,
              **search_params}
  params["n_cycles"] = max(1, int(params["n_cycles"]) // mpi.size)
  for key in ("n_warmup_cycles", "length_cycle"):
    if key in params:
      params[key] = int(params[key])
  if params.get("random_seed") is not None:
    params["random_seed"] = postproc.seed_for_rank(params["random_seed"])
  # the tail fit of the self-energy, from the keys of triqs.solver_utils.tail_fit
  tail_fit = {"fit_min_w": 2.5, "fit_max_w": 10.0, "fit_max_moment": 7,
              **{key: params.pop(key) for key in list(params) if key.startswith("fit_")}}
  postprocess = mt.TailFitParams(**tail_fit) if params.pop("perform_tail_fit", True) else "dyson"

  max_dlr_index = max(abs(iw.index) for iw in triqs_problem.mesh_f)
  n_iw = int(1.4 * max_dlr_index)
  if postprocess != "dyson" and tail_fit.get("fit_max_w") is not None:
    n_iw = max(n_iw, int(0.5 * (tail_fit["fit_max_w"] * beta / np.pi - 1.0)) + 1)
  # the uniform mesh covers the DLR range, where the results are read
  params["n_iw"] = max(int(params.get("n_iw", n_iw)), max_dlr_index + 1)
  params.setdefault("n_tau", max(10001, 6 * int(params["n_iw"]) + 1))
  params.setdefault("n_tau_bosonic", max(100001, int(2 * beta * problem.dlr_wmax) + 1))
  params.setdefault("dyn_n_l", 300)
  if not occupations_only:
    groups = [[int(b) for b in group] for group in problem.degenerate_blk or []]
    # nn_tau from the occupation kinks (measure_D0_corr), for the polarization
    params = {**dict(measure_nn_tau=True, measure_D0_corr=True, postprocess=postprocess,
                     symmetrize_func=modest.symmetrize, degenerate_blk=groups or None), **params}

  solve = mt.solve_density if occupations_only else mt.solve_generic
  with redirect_solver_output(solver_output):
    results = solve(triqs_problem.delta_iw, triqs_problem.h0_op, triqs_problem.h_int,
                    D0_iw=triqs_problem.u_weiss_iw, **params)
  S = results.Solver

  density_matrix = results.density_matrix
  orbital_occupations = {name: np.diag(density_matrix[b]).real.copy() for b, (name, _) in enumerate(gf_struct)}
  total_density = float(sum(occ.sum() for occ in orbital_occupations.values()))
  diagnostics = {"average_sign": float(np.real(S.average_sign)), "average_order": float(S.average_order)}
  if occupations_only:
    return ImpurityResult(orbital_occupations=orbital_occupations, density=total_density,
                          diagnostics=diagnostics)
  diagnostics["auto_corr_time"] = float(np.max(np.asarray(S.auto_corr_time)))
  return _post_process(results, problem, orbital_occupations, total_density, diagnostics)


def _post_process(results, problem, orbital_occupations, total_density, diagnostics):
  """
  Bring the results of ``solve_generic`` from the library's meshes to the IAFT meshes.

  Parameters
  ----------
  results : move_to_triqs_cthyb.CthybResults
  problem : ImpurityProblem
  orbital_occupations : dict of str -> ndarray
      Occupation of every orbital, per block.
  total_density : float
  diagnostics : dict

  Returns
  -------
  ImpurityResult
      ``Sigma_infty`` is ``results.Sigma_HartreeFock``; ``Sigma_iw_data`` and ``G_iw_data`` are
      ``Sigma_dynamic`` and ``G_iw`` at the IAFT points, read off the uniform mesh where it
      holds them; ``Pi_iw_data`` and ``W_iw_data`` are ``Pi_iw`` and ``W_iw`` at the IAFT points.
  """
  iaft, beta = problem.iaft, problem.beta
  wn_f = iaft.wn_mesh('f')
  wn_b = iaft.wn_mesh('b', positive_only=True)
  S = results.Solver
  # the DLR extrapolation beyond the uniform mesh does not keep a function Hermitian to rounding
  G, sigma_dyn = [[postproc.hermitize_matsubara(block, wn_f) for block in
                   postproc.eval_uniform_then_dlr(g, wn_f, "Fermion", beta, problem.dlr_wmax, problem.dlr_eps)]
                  for g in (results.G_iw, results.Sigma_dynamic)]
  # the density correlator was not measured: no polarization
  Pi = W = None
  if "Pi_iw" in results:
    Pi = [postproc.eval_on_points(results.Pi_iw, wn_b, "Boson", beta).real.astype(complex)]
    W = [postproc.eval_on_points(results.W_iw, wn_b, "Boson", beta).real.astype(complex)]
  return ImpurityResult(
    orbital_occupations=orbital_occupations, density=total_density,
    Sigma_infty=[np.asarray(sigma, dtype=complex) for sigma in results.Sigma_HartreeFock],
    Sigma_iw_data=sigma_dyn, G_iw_data=G,
    Pi_iw_data=Pi, W_iw_data=W,
    diagnostics=diagnostics,
    solver_data={"G_tau": S.G_tau, "Sigma_iw": results.Sigma_iw,
                 "density_matrix": results.density_matrix})
