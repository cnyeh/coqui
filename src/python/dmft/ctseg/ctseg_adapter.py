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
Solver adapter of TRIQS/ctseg: the CoQuí side of the library (``solver.type = "ctseg"``).
"""
import numpy as np
import triqs.utility.mpi as mpi
import triqs_modest as modest

from coqui.dmft.io import redirect_solver_output
from coqui.dmft.solver_api import ImpurityResult
from coqui.dmft.triqs_utils import problem_to_triqs
from coqui.dmft import qmc_postproc as postproc
from coqui.dmft.ctseg import config_reuse
from coqui.dmft.ctseg import move_to_triqs_ctseg as mt


def solve(problem, solver_params, *, chkpt=None, solver_output=None):
  """
  Solve one impurity problem with TRIQS/ctseg. Collective over the MPI ranks.

  Parameters
  ----------
  problem : ImpurityProblem
  solver_params : dict
      The ``solver`` table of the impurity block without its ``type``: the parameters of
      ``move_to_triqs_ctseg.solve_generic``, plus ``reuse_config``: start from the stored
      configuration of the previous iteration and store the final one. ``n_cycles`` is the
      total over the MPI ranks.
  chkpt : dict or None, optional
      ``{"h5", "impurity", "iteration", "save"}``: where ``reuse_config`` reads the
      configuration of the previous iteration and, with ``save``, stores this one.
  solver_output : str or None, optional
      File the console output of the library is appended to; ``None`` leaves it on the console.

  Returns
  -------
  ImpurityResult
      With the self-energy, the Green's function, the polarization and the screened interaction.
  """
  return _solve(problem, solver_params, None, chkpt, solver_output)


def solve_occupations(problem, solver_params, search_params, *, chkpt=None, solver_output=None):
  """
  Solve one impurity problem with TRIQS/ctseg for the occupations only, as the impurity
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
      As in ``solve``; an occupations-only solve never stores its configuration.

  Returns
  -------
  ImpurityResult
      With the occupations, the density and the diagnostics.
  """
  return _solve(problem, solver_params, search_params, chkpt, solver_output)


def _solve(problem, solver_params, search_params, chkpt, solver_output):
  """
  Convert the problem to TRIQS containers, set the parameters, and call
  ``move_to_triqs_ctseg.solve_generic`` (``solve_density`` for an occupations-only solve).

  Defaults where the tables are silent: ``n_tau`` and ``n_tau_bosonic`` are
  ``max(500001, 2 beta dlr_wmax + 1)``; ``n_iw`` is 1.4 times the largest index of the DLR
  meshes; ``analytic_hf`` is True.

  Parameters
  ----------
  problem, solver_params, chkpt, solver_output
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
  for key in ("n_warmup_cycles", "restart_n_warmup_cycles", "length_cycle"):
    if key in params:
      params[key] = int(params[key])
  if params.get("random_seed") is not None:
    params["random_seed"] = postproc.seed_for_rank(params["random_seed"])
  params.setdefault("n_tau", max(500001, int(2 * beta * problem.dlr_wmax) + 1))
  params.setdefault("n_tau_bosonic", params["n_tau"])
  max_dlr_index = max(abs(iw.index) for mesh in (triqs_problem.mesh_f, triqs_problem.mesh_b) for iw in mesh)
  params.setdefault("n_iw", int(1.4 * max_dlr_index))
  params.setdefault("analytic_hf", True)
  if not occupations_only:
    groups = [[int(b) for b in group] for group in problem.degenerate_blk or []]
    params = {**dict(measure_nn_nu_dlr=True, symmetrize_func=modest.symmetrize, degenerate_blk=groups or None),
              **params}

  # the final configuration of the previous iteration, if stored and compatible
  reuse_config = params.pop("reuse_config", False) and chkpt is not None
  if reuse_config:
    initial_config, config_source_iter = config_reuse.read_initial_config(
      chkpt, beta, gf_struct, log_level=2 if occupations_only else 1)
  else:
    initial_config, config_source_iter = None, -1

  solve = mt.solve_density if occupations_only else mt.solve_generic
  with redirect_solver_output(solver_output):
    results = solve(triqs_problem.delta_iw, triqs_problem.h0_op, triqs_problem.h_int,
                  D0_iw=triqs_problem.u_weiss_iw, initial_config=initial_config, **params)
  S = results.Solver

  # Store the final configuration of this iteration.
  if reuse_config and not occupations_only and chkpt.get("save", False):
    config_reuse.save_to_chkpt(chkpt["h5"], chkpt["iteration"], chkpt["impurity"], S.final_config)

  orbital_occupations = {name: np.asarray(S.results.densities[name], dtype=float) for name, _ in gf_struct}
  total_density = float(sum(occ.sum() for occ in orbital_occupations.values()))
  diagnostics = {"average_order": S.results.average_order_Delta, "average_sign": S.results.average_sign,
                 "restarted_from_config": bool(getattr(S.results, "restarted_from_config", False)),
                 "config_source_iter": config_source_iter,
                 "warmup_trace": getattr(S.results, "warmup_trace", None)}
  if occupations_only:
    return ImpurityResult(orbital_occupations=orbital_occupations, density=total_density,
                          diagnostics=diagnostics)
  return _post_process(results, problem, orbital_occupations, total_density, diagnostics)


def _post_process(results, problem, orbital_occupations, total_density, diagnostics):
  """
  Bring the results of ``solve_generic`` from the library's DLR meshes to the IAFT meshes.

  Parameters
  ----------
  results : move_to_triqs_ctseg.CtsegResults
  problem : ImpurityProblem
  orbital_occupations : dict of str -> ndarray
      Occupation of every orbital, per block.
  total_density : float
  diagnostics : dict

  Returns
  -------
  ImpurityResult
      ``Sigma_infty`` is ``results.Sigma_HartreeFock``; ``Sigma_iw_data``, ``G_iw_data``,
      ``Pi_iw_data`` and ``W_iw_data`` are ``Sigma_dynamic``, ``G_iw``, ``Pi_iw`` and ``W_iw``
      at the IAFT points.
  """
  iaft, beta = problem.iaft, problem.beta
  wn_f = iaft.wn_mesh('f')
  wn_b = iaft.wn_mesh('b', positive_only=True)
  # the interpolation from the library's DLR nodes does not keep a function Hermitian to rounding
  sigma_dyn = [postproc.hermitize_matsubara(sigma, wn_f)
               for sigma in postproc.eval_on_points(results.Sigma_dynamic, wn_f, "Fermion", beta)]
  G = [postproc.hermitize_matsubara(g, wn_f)
       for g in postproc.eval_on_points(results.G_iw, wn_f, "Fermion", beta)]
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
    solver_data={key: results[key] for key in ("G_iw", "Sigma_iw", "Pi_iw", "W_iw", "Chi_iw") if key in results})
