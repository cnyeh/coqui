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
Solver adapter of TRIQS/ctint: the CoQuí side of the library (``solver.type = "ctint"``).
"""
import numpy as np
import triqs.utility.mpi as mpi
import triqs_modest as modest

from coqui.dmft.io import redirect_solver_output
from coqui.dmft.solver_api import ImpurityResult
from coqui.dmft.triqs_utils import problem_to_triqs
from coqui.dmft import qmc_postproc as postproc
from coqui.dmft.ctint import move_to_triqs_ctint as mt

# half-widths [diagonal shifts, cross entries] of the alpha shifts, by ``alpha_mode``
_DELTA = {"automatic": (0.02, 0.02), "trivial": (0.51, 0.01)}


def solve(problem, solver_params, *, chkpt=None, solver_output=None):
  """
  Solve one impurity problem with TRIQS/ctint. Collective over the MPI ranks.

  Parameters
  ----------
  problem : ImpurityProblem
  solver_params : dict
      The ``solver`` table of the impurity block without its ``type``: the parameters of
      ``triqs_ctint.Solver.solve`` and of its constructor. ``n_cycles`` is the total over the
      MPI ranks.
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
  Solve one impurity problem with TRIQS/ctint for the occupations only, as the impurity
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
  ``move_to_triqs_ctint.solve_generic`` (``solve_density`` for an occupations-only solve).

  Defaults where the tables are silent: ``n_tau`` and ``n_tau_dynamical_interactions`` are
  ``max(10001, 2 beta dlr_wmax + 1)``; ``delta`` is ``[0.02, 0.02]`` for ``alpha_mode =
  "automatic"`` and ``[0.51, 0.01]`` for ``"trivial"``; ``n_s`` is 2.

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

  # Resolve solver_params and search_params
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

  params.setdefault("n_tau", max(10001, int(2 * beta * problem.dlr_wmax) + 1))
  params.setdefault("n_tau_dynamical_interactions", params["n_tau"])
  params.setdefault("n_s", 2)
  if "alpha" in params:
    params["alpha"] = np.asarray(params["alpha"], dtype=float)
  elif params.get("alpha_mode", "automatic") in _DELTA:      # an unknown mode is the library's to reject
    params.setdefault("delta", list(_DELTA[params.get("alpha_mode", "automatic")]))
  
  if not occupations_only:
    groups = [[int(b) for b in group] for group in problem.degenerate_blk or []]
    params = {**dict(measure_chiAB_tau=True, symmetrize_func=modest.symmetrize, degenerate_blk=groups),
              **params}

  # CT-INT's action carries 1/2 in front of the retarded interaction
  D0_iw = triqs_problem.u_weiss_iw.copy()
  for name1, name2 in D0_iw.indices:
    D0_iw[name1, name2].data[:] *= 0.5
  solve = mt.solve_density if occupations_only else mt.solve_generic
  with redirect_solver_output(solver_output):
    results = solve(triqs_problem.delta_iw, triqs_problem.h0_blocks, triqs_problem.h_int, D0_iw=D0_iw,
                    **params)

  # per block: the density matrix, its diagonal (the orbital occupations); their sum (the total density)
  density_matrix = results.density_matrix
  orbital_occupations = {name: np.diag(density_matrix[b]).real.copy() for b, (name, _) in enumerate(gf_struct)}
  total_density = float(sum(occ.sum() for occ in orbital_occupations.values()))
  diagnostics = {"average_sign": float(np.real(results.Solver.average_sign)), 
                 "average_order": float(results.Solver.average_k),
                 "alpha_n_s": int(params["n_s"])}
  if "delta" in params:
    delta = params["delta"]
    diagnostics["alpha_delta"] = np.array(delta if np.ndim(delta) else [delta, delta], dtype=float)

  if occupations_only:
    return ImpurityResult(orbital_occupations=orbital_occupations, density=total_density,
                          diagnostics=diagnostics)
  return _post_process(results, problem, orbital_occupations, total_density, diagnostics)


def _post_process(results, problem, orbital_occupations, total_density, diagnostics):
  """
  Bring the results of ``solve_generic`` from the library's DLR meshes to the IAFT meshes.

  Parameters
  ----------
  results : move_to_triqs_ctint.CtintResults
  problem : ImpurityProblem
  orbital_occupations : dict of str -> ndarray
      Occupation of every orbital, per block.
  total_density : float
  diagnostics : dict

  Returns
  -------
  ImpurityResult
      ``Sigma_infty`` is ``results.Sigma_HartreeFock``; ``Sigma_iw_data``, ``Pi_iw_data`` and
      ``W_iw_data`` are ``Sigma_dynamic``, ``Pi_iw`` and ``W_iw`` at the IAFT points;
      ``G_iw_data`` is ``(G0s^-1 - Sigma_dyn - M_hartree)^-1`` at the IAFT points, with ``G0s``
      and ``M_hartree`` of the solver.
  """
  gf_struct, iaft, beta, groups = problem.gf_struct, problem.iaft, problem.beta, problem.degenerate_blk
  wn_f = iaft.wn_mesh('f')
  wn_b = iaft.wn_mesh('b', positive_only=True)
  S = results.Solver
  # the interpolation from the library's DLR nodes does not keep Sigma Hermitian to rounding
  sigma_dyn = [postproc.hermitize_matsubara(sigma, wn_f)
               for sigma in postproc.eval_on_points(results.Sigma_dynamic, wn_f, "Fermion", beta)]
  # G by Dyson at the IAFT points: an interpolated G must not enter a later Dyson inversion
  g0_shift = postproc.eval_on_points(S.G0_shift_iw, wn_f, "Fermion", beta)
  # G0_shift and M_hartree belong to one block: only their combination is equal over a degenerate group
  # M_hartree is the library's Monte Carlo accumulator as measured, Hermitian only on average
  m_hartree = [np.asarray(S.M_hartree[b], dtype=complex) for b in range(len(gf_struct))]
  m_hartree = [0.5 * (m + m.conj().T) for m in m_hartree]
  G = postproc.average_blocks([np.linalg.inv(np.linalg.inv(a) - sigma - m_hartree[b])
                               for b, (a, sigma) in enumerate(zip(g0_shift, sigma_dyn))], groups)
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
    solver_data={"M_tau": S.M_tau, "G_iw": S.G_iw,
                 "density": [np.asarray(S.density[b]) for b in range(len(gf_struct))],
                 "chiAB_tau": S.chiAB_tau})
