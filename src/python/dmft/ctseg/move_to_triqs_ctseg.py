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
Code of the CT-SEG backend whose place is the TRIQS/ctseg library, written as it would stand
there: it imports only the library and TRIQS, and follows the library's code style. The adapter
calls ``solve_generic`` or ``solve_density``.

Variants of the functions of the same names in ``triqs_ctseg.solve_generic``; every departure
from the library's body is marked ``# addition:``:

``solve_generic``
    Added: (1) ``initial_config``, a configuration the Monte Carlo starts from, with
    ``restart_n_warmup_cycles`` warm-up cycles in place of ``n_warmup_cycles``; (2) the DLR
    parameters of the input mesh are handed to the ``nn_nu_dlr`` measurement; (3)
    ``Sigma_dynamic`` is sampled on the DLR mesh of the input, like ``Sigma_iw`` and ``G_iw``;
    (4) the result carries ``Pi_iw``, ``W_iw`` and ``Chi_iw``, which
    ``triqs.solver_utils.SolverResults`` has no field for (``CtsegResults``); (5) ``nn_tau``
    is not measured unless asked for.
``solve_density``
    Added: (1).
"""
from dataclasses import dataclass
from typing import Any

import triqs.utility.mpi as mpi
from triqs.gfs import MeshDLRImFreq, MeshImFreq
from triqs.solver_utils import SolverResults, make_gf_dlr_imfreq
from triqs_ctseg.solve_generic import _canonicalize_h_loc0, _prepare_solver, _prepare_delta_tau
from triqs_ctseg.postprocessing import postprocess


@dataclass
class CtsegResults(SolverResults):
    """``triqs.solver_utils.SolverResults`` with the two-particle results of the post-processing.

    Attributes
    ----------
    Pi_iw : Gf, optional
        Density-density polarization.
    W_iw : Gf, optional
        Screened interaction without the bare interaction.
    Chi_iw : Gf, optional
        Density-density correlator.
    """
    Pi_iw: Any | None = None
    W_iw: Any | None = None
    Chi_iw: Any | None = None


def _run_solver(Delta_iw, h_loc0, h_int, D0_iw, solve_density_only, initial_config=None, **params):
    """Set up the solver, run MC, and return (S, post_proc_params)."""
    gf_struct = [(bl, gf.target_shape[0]) for (bl, gf) in Delta_iw]
    h_loc0_op, h_loc0_bl = _canonicalize_h_loc0(h_loc0, gf_struct)

    # addition: the warm-up of a solve that starts from a given configuration
    params = params.copy()
    restart_n_warmup_cycles = params.pop('restart_n_warmup_cycles', None)

    S, n_tau, solver_params, post_proc_params = _prepare_solver(
        Delta_iw, h_loc0_bl, h_int,
        solve_density_only=solve_density_only, **params,
    )
    _prepare_delta_tau(S, Delta_iw, D0_iw, n_tau)

    # addition: the nn_nu_dlr measurement on the DLR parameters of the input mesh
    mesh = Delta_iw.mesh
    if isinstance(mesh, MeshDLRImFreq):
        solver_params.setdefault('dlr_omega_max', mesh.w_max)
        solver_params.setdefault('dlr_epsilon', mesh.eps)

    # addition: nn_tau is measured only on request; the post-processing reads nn_nu_dlr
    solver_params['measure_nn_tau'] = bool(params.get('measure_nn_tau', False)) and not solve_density_only

    # addition: start the Monte Carlo from a given configuration
    if initial_config is not None:
        S.initial_config = initial_config
        if restart_n_warmup_cycles is not None:
            solver_params['n_warmup_cycles'] = restart_n_warmup_cycles

    mpi.report("Solving the impurity problem with CT-SEG"
               + (" for density" if solve_density_only else ""))
    S.solve(h_loc0=h_loc0_op, h_int=h_int, **solver_params)
    return S, post_proc_params


def solve_generic(
    Delta_iw,
    h_loc0,
    h_int,
    D0_iw=None,
    symmetrize_func=None,
    initial_config=None,
    **solver_interface_params,
):
    """Solve the impurity problem using CT-SEG.

    Parameters
    ----------
    Delta_iw : BlockGf
        Hybridization function on MeshImFreq or MeshDLRImFreq.
    h_loc0 : Operator | list[np.ndarray]
        Local non-interacting Hamiltonian. Accepted as either a many_body_operator
        or an iterable of dense block matrices (one per block in Delta_iw).
    h_int : Operator
        Interaction Hamiltonian.
    D0_iw : Block2Gf, optional
        Bosonic Weiss field for dynamic interactions.
    symmetrize_func : callable, optional
        Symmetrization function for post-processing.
    initial_config : ConfigDataT, optional
        Configuration the Monte Carlo starts from. Its warm-up is ``restart_n_warmup_cycles``
        of the parameters, if given, in place of ``n_warmup_cycles``.
    **solver_interface_params
        Solver and post-processing parameters (n_iw, n_tau, n_cycles, etc.).

    Returns
    -------
    CtsegResults
    """
    S, post_proc_params = _run_solver(
        Delta_iw, h_loc0, h_int, D0_iw,
        solve_density_only=False, initial_config=initial_config, **solver_interface_params,
    )

    pp_results = postprocess(S, symmetrize_func=symmetrize_func, **post_proc_params)

    # addition: Sigma_dynamic on the DLR mesh of the input, as Sigma_iw and G_iw
    mesh = Delta_iw.mesh
    if isinstance(mesh, MeshDLRImFreq) and isinstance(pp_results['Sigma_dynamic'].mesh, MeshImFreq):
        pp_results['Sigma_dynamic'] = make_gf_dlr_imfreq(pp_results['Sigma_dynamic'], w_max=mesh.w_max, eps=mesh.eps)

    result_kwargs = {k: v for k, v in pp_results.items() if v is not None}
    result_kwargs['Solver'] = S
    # addition: CtsegResults, for Pi_iw, W_iw and Chi_iw
    return CtsegResults(**result_kwargs)


def solve_density(
    Delta_iw,
    h_loc0,
    h_int,
    D0_iw=None,
    initial_config=None,
    **solver_interface_params,
):
    """Solve the impurity problem with CT-SEG, measuring only densities.

    Parameters
    ----------
    Delta_iw : BlockGf
        Hybridization function on MeshImFreq or MeshDLRImFreq.
    h_loc0 : Operator | list[np.ndarray]
        Local non-interacting Hamiltonian.
    h_int : Operator
        Interaction Hamiltonian.
    D0_iw : Block2Gf, optional
        Bosonic Weiss field for dynamic interactions.
    initial_config : ConfigDataT, optional
        Configuration the Monte Carlo starts from. Its warm-up is ``restart_n_warmup_cycles``
        of the parameters, if given, in place of ``n_warmup_cycles``.
    **solver_interface_params
        Solver parameters (n_iw, n_tau, n_cycles, etc.).

    Returns
    -------
    SolverResults
    """
    S, _ = _run_solver(
        Delta_iw, h_loc0, h_int, D0_iw,
        solve_density_only=True, initial_config=initial_config, **solver_interface_params,
    )
    return SolverResults(Solver=S)
