"""
Impurity-solver interface of the DMFT package (coqui.dmft.solver_api). No TRIQS solver needed.
Serial: python -m pytest <this file> -v     (from outside the repository)
MPI:    mpirun -n 2 python -m pytest <this file> -v
"""
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("coqui._lib.iaft_module", reason="the DLR IAFT binding is required")

from coqui.utils.imag_axes_ft import IAFT
from coqui.dmft import solver_api
from coqui.dmft.solver_api import (ImpurityProblem, ImpurityResult, register_solver_adapter,
                                   get_solver_adapter)

_GF_STRUCT = [("up_0", 1), ("down_0", 1)]


@pytest.fixture(scope="module")
def iaft():
    return IAFT(beta=20.0, wmax=20.0, prec="medium", verbose=False, basis="dlr")


def _problem(iaft, **overrides):
    nw_f = iaft.nw_f
    nw_b_pos = len(iaft.wn_mesh("b", positive_only=True))
    fields = dict(
        gf_struct=_GF_STRUCT, iaft=iaft, dlr_wmax=20.0, dlr_eps=1e-10,
        h0_sab=np.full((2, 1, 1), -0.5, dtype=complex),
        delta_wsab=np.zeros((nw_f, 2, 1, 1), dtype=complex),
        v_abcd=np.full((1, 1, 1, 1), 2.0, dtype=complex),
        u_weiss_wabcd=np.zeros((nw_b_pos, 1, 1, 1, 1), dtype=complex),
        target_density=1.0, degenerate_blk=[[0, 1]])
    fields.update(overrides)
    return ImpurityProblem(**fields)


def test_impurity_problem(iaft):
    """ImpurityProblem validates its arrays against gf_struct and the IAFT meshes.

    Setup: a one-orbital problem on a DLR IAFT (beta 20, wmax 20).

    Cases:
      1. Valid problem: norb is 1; beta is the IAFT's; real_hamiltonian is True unless given; dataclasses.replace(
         problem, mu_shift=0.3) is how the chemical-potential search shifts it: a shallow copy,
         the original untouched.
      2. delta_wsab with the wrong mesh length raises ValueError naming delta_wsab.
      3. h0_sab with the wrong orbital count raises ValueError naming h0_sab.
      4. gf_struct whose spins have different orbital counts raises ValueError.
    """
    problem = _problem(iaft)
    assert problem.norb == 1 and problem.beta == iaft.beta
    assert problem.real_hamiltonian is True and _problem(iaft, real_hamiltonian=False).real_hamiltonian is False
    shifted = replace(problem, mu_shift=0.3)
    assert shifted.mu_shift == 0.3 and problem.mu_shift == 0.0
    assert shifted.h0_sab is problem.h0_sab          # a shallow copy: arrays are shared
    with pytest.raises(ValueError, match="delta_wsab"):
        _problem(iaft, delta_wsab=np.zeros((3, 2, 1, 1), dtype=complex))
    with pytest.raises(ValueError, match="h0_sab"):
        _problem(iaft, h0_sab=np.zeros((2, 2, 2), dtype=complex))
    with pytest.raises(ValueError, match="orbital"):
        _problem(iaft, gf_struct=[("up_0", 1), ("down_0", 2)])


def test_impurity_result(iaft):
    """ImpurityResult validates shapes against the problem and flattens to the Res dict.

    Setup: the problem of test_impurity_problem; arrays of the right shapes.

    Cases:
      1. Production result: solver_agnostic_results() has the five arrays, occupations and density
         and nothing else (the keys every backend returns); solver_native_output() is solver_data and
         the diagnostics in one dict without the None-valued entries (h5 cannot store them), and
         raises ValueError for a name used by both;
         validate(problem) passes; occupations_only is False.
      2. Density-only result (no Sigma): occupations_only is True; solver_agnostic_results() raises ValueError.
      3. Pi_iw_data without W_iw_data raises ValueError.
      4. A Sigma_iw_data block with the wrong mesh length fails validate(problem) with ValueError.
      5. A production result without a polarization (Pi_iw_data and W_iw_data None, as a backend
         returns for a non-density h_int): solver_agnostic_results() carries both keys with the
         value None, so that merging it into Res overwrites a previous iteration's polarization
         instead of silently keeping it.
    """
    problem = _problem(iaft)
    nw_f = iaft.nw_f
    nw_b_pos = len(iaft.wn_mesh("b", positive_only=True))
    occ = {"up_0": np.array([0.5]), "down_0": np.array([0.5])}
    full = ImpurityResult(
        orbital_occupations=occ, density=1.0,
        Sigma_infty=[np.zeros((1, 1)), np.zeros((1, 1))],
        Sigma_iw_data=[np.zeros((nw_f, 1, 1), complex)] * 2,
        G_iw_data=[np.zeros((nw_f, 1, 1), complex)] * 2,
        Pi_iw_data=[np.zeros((nw_b_pos, 1, 1))], W_iw_data=[np.zeros((nw_b_pos, 1, 1))],
        diagnostics={"average_sign": 1.0, "warmup_trace": None},
        solver_data={"M_tau": np.ones(2)})
    full.validate(problem)
    flat = full.solver_agnostic_results()
    assert set(flat) == {"orbital_occupations", "density", "Sigma_infty", "Sigma_iw_data",
                         "G_iw_data", "Pi_iw_data", "W_iw_data"}
    assert set(full.solver_native_output()) == {"M_tau", "average_sign"}
    with pytest.raises(ValueError, match="average_sign"):
        ImpurityResult(orbital_occupations=occ, density=1.0, diagnostics={"average_sign": 1.0},
                       solver_data={"average_sign": 2.0}).solver_native_output()
    assert full.occupations_only is False
    dens = ImpurityResult(orbital_occupations=occ, density=1.0)
    assert dens.occupations_only is True
    with pytest.raises(ValueError, match="occupations-only"):
        dens.solver_agnostic_results()
    with pytest.raises(ValueError, match="W_iw_data"):
        ImpurityResult(orbital_occupations=occ, density=1.0, Pi_iw_data=[np.zeros((nw_b_pos, 1, 1))])
    bad = ImpurityResult(orbital_occupations=occ, density=1.0,
                         Sigma_infty=full.Sigma_infty, G_iw_data=full.G_iw_data,
                         Sigma_iw_data=[np.zeros((3, 1, 1), complex)] * 2)
    with pytest.raises(ValueError, match="Sigma_iw_data"):
        bad.validate(problem)
    no_pi = ImpurityResult(orbital_occupations=occ, density=1.0, Sigma_infty=full.Sigma_infty,
                           Sigma_iw_data=full.Sigma_iw_data, G_iw_data=full.G_iw_data)
    flat = no_pi.solver_agnostic_results()
    assert "Pi_iw_data" in flat and flat["Pi_iw_data"] is None and flat["W_iw_data"] is None


def test_solver_adapter_registry(monkeypatch):
    """get_solver_adapter returns the adapter registered under a solver type.

    Setup: an object with a solve function registered under "dummy"; one entry added to the
    table of shipped adapters whose module does not exist.

    Cases:
      1. A registered name returns the registered object itself.
      2. A name that is not registered raises ValueError naming "unknown solver type" and listing
         the shipped and the registered names (no misleading missing-package error); so does a
         type that is not a string.
      3. A shipped entry whose module does not exist raises ImportError naming the module and
         the package it needs.
      4. register_solver_adapter rejects an object without a callable solve.
    """
    class DummyAdapter:
        """An adapter stand-in: it has the production solve and solves nothing."""
        @staticmethod
        def solve(problem, solver_params, *, chkpt=None, solver_output=None):
            raise NotImplementedError

    register_solver_adapter("dummy", DummyAdapter)
    assert get_solver_adapter("dummy") is DummyAdapter
    with pytest.raises(ValueError, match="unknown solver type.*cthyb.*ctint.*ctseg.*dummy"):
        get_solver_adapter("no_such_solver")
    with pytest.raises(ValueError, match="unknown solver type"):
        get_solver_adapter(3)
    monkeypatch.setitem(solver_api._SHIPPED_ADAPTERS, "broken", ("no_such_package.adapter", "no_such_package"))
    with pytest.raises(ImportError, match="no_such_package"):
        get_solver_adapter("broken")
    with pytest.raises(TypeError, match="solve"):
        register_solver_adapter("result", ImpurityResult)
