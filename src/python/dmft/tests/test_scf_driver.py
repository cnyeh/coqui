"""
Per-impurity step of the GW+EDMFT driver (coqui.dmft.scf_driver._solve_impurity and
_degenerate_blocks, _check_solver_adapter) on the Hubbard–Holstein dimer with CT-SEG.
Serial: python -m pytest <this file> -v     (from outside the repository)
MPI:    mpirun -n 2 python -m pytest <this file> -v
"""
import numpy as np
import pytest

pytest.importorskip("triqs", reason="triqs is required for dmft tests")
pytest.importorskip("triqs_ctseg", reason="triqs_ctseg is required for this test")
pytest.importorskip("coqui._lib.iaft_module", reason="the DLR IAFT binding is required")

from triqs.utility import mpi
from coqui.dmft.ctseg import ctseg_adapter
from coqui.dmft.scf_driver import _solve_impurity, _check_solver_adapter, _degenerate_blocks
from coqui.dmft.solver_api import register_solver_adapter
from coqui.dmft.tests.hubbard_holstein_dimer import DimerParams, DimerED, make_iaft, make_problem

_SOLVER = {"n_cycles": 100000, "n_warmup_cycles": 2000, "length_cycle": 50, "random_seed": 21,
           "perform_tail_fit": False, "analytic_hf": True}
_DENSITY_TOL = 0.02 + 3 * 1.4e-3     # search tolerance + 3 sigma of the search's density estimate


def test_solve_impurity_chemical_potential():
    """_solve_impurity finds the impurity chemical potential that reproduces the target density
    through occupations-only solves, then runs the production solve at that shift.

    Setup: the dimer at its default level eps; the target density is the ED density of the
    dimer at eps - 0.3 (so the exact answer is mu_imp = 0.3); search tolerance 0.02; CT-SEG at
    the budget _SOLVER with the search at 20 % of it.

    Cases:
      1. problem.mu_shift on return reproduces the target: the ED density at eps - mu_shift is within
         _DENSITY_TOL of the target (checked through ED, not through Monte Carlo). The search
         stops on a Monte Carlo density estimate inside the 0.02 band, so the exact density at
         the returned shift can sit up to the estimate's noise outside it: _DENSITY_TOL is the
         search tolerance plus three times the density spread of a 20 000-cycle solve
         (1.4e-3 scaled from the 9e-4 three-seed spread measured at 200 000 cycles).
      2. The production result is at the shifted level: its density is within _DENSITY_TOL of
         the target.
      3. Without chemical_potential: mu_shift stays 0 and the density is the unshifted ED density
         within _DENSITY_TOL.
    """
    params = DimerParams()
    iaft = make_iaft(params)
    problem = make_problem(params, iaft, dlr_wmax=20.0, dlr_eps=1e-10)
    shifted_ed = DimerED(DimerParams(eps=params.eps - 0.3))
    target = float(shifted_ed.occupations().sum())
    problem.target_density = target
    imp_params = {"chemical_potential": {"tolerance": 0.02},
                  "solver": dict(_SOLVER, type="ctseg"), "solver_chemical_potential": {"n_cycles": 20000}}
    result = _solve_impurity(problem=problem, imp_params=imp_params, chkpt=None)
    found = float(DimerED(DimerParams(eps=params.eps - problem.mu_shift)).occupations().sum())
    assert abs(found - target) < _DENSITY_TOL
    assert abs(result.density - target) < _DENSITY_TOL
    problem.mu_shift = 0.0
    result = _solve_impurity(problem=problem, imp_params={"solver": dict(_SOLVER, type="ctseg")}, chkpt=None)
    assert problem.mu_shift == 0.0
    assert abs(result.density - DimerED(params).occupations().sum()) < _DENSITY_TOL


def test_degenerate_blocks_and_check_solver_adapter():
    """_degenerate_blocks decides the degenerate groups of an impurity and _check_solver_adapter
    accepts an impurity block whose solver adapter can do what the block asks for.

    Setup: the dimer's hybridization in an Input dict, as the loop lays it out.

    Cases:
      1. _degenerate_blocks returns the explicit groups of imp_params, the inferred groups of
         the dimer's hybridization (both orbitals degenerate: [[0, 1]] from ModEST on the same
         real-forced Delta) when only degenerate_blk_thresh is set, and None when neither is
         set; it modifies no argument.
      2. _check_solver_adapter accepts a ctseg block with a chemical-potential search and one
         without; a block with an unknown solver type raises ValueError naming it.
      3. An adapter without solve_occupations (an object with only solve, registered under
         "nosearch" for the test): accepted for a block without a search; ValueError naming
         solve_occupations for a block with a chemical_potential entry.
      4. A block with a solver_chemical_potential table and no chemical_potential entry (the
         table would never be read): ValueError naming chemical_potential.
    """
    params = DimerParams()
    iaft = make_iaft(params)
    problem = make_problem(params, iaft, dlr_wmax=20.0, dlr_eps=1e-10)
    Input = {"delta_iw": problem.delta_wsab, "gf_struct": problem.gf_struct, "degenerate_blk": [[0, 1]]}
    imp_params = {"degenerate_blk": [[1, 0]], "degenerate_blk_thresh": 1e-3}
    assert _degenerate_blocks(Input=Input, imp_params=imp_params, iaft=iaft, dlr_wmax=20.0,
                              dlr_eps=1e-10) == [[1, 0]]
    imp_params = {"degenerate_blk_thresh": 1e-3}
    inferred = _degenerate_blocks(Input=Input, imp_params=imp_params, iaft=iaft, dlr_wmax=20.0,
                                  dlr_eps=1e-10)
    assert [sorted(map(int, g)) for g in inferred] == [[0, 1]]
    assert imp_params == {"degenerate_blk_thresh": 1e-3} and Input["degenerate_blk"] == [[0, 1]]
    assert _degenerate_blocks(Input=Input, imp_params={}, iaft=iaft, dlr_wmax=20.0, dlr_eps=1e-10) is None
    blocks = [{"solver": dict(_SOLVER, type="ctseg"), "solver_chemical_potential": {"n_cycles": 40 * mpi.size},
               "chemical_potential": {"tolerance": 0.1}},
              {"solver": dict(_SOLVER, type="ctseg")}]
    for index, block in enumerate(blocks):
        _check_solver_adapter(imp_index=index, imp_params=block)
    with pytest.raises(ValueError, match="no_such_solver"):
        _check_solver_adapter(imp_index=0, imp_params={"solver": {"type": "no_such_solver"}})

    class NoSearchAdapter:
        """An adapter with the production solve only."""
        @staticmethod
        def solve(problem, solver_params, *, chkpt=None, solver_output=None):
            raise NotImplementedError

    register_solver_adapter("nosearch", NoSearchAdapter)
    _check_solver_adapter(imp_index=0, imp_params={"solver": {"type": "nosearch"}})
    with pytest.raises(ValueError, match="solve_occupations"):
        _check_solver_adapter(imp_index=0, imp_params={"solver": {"type": "nosearch"},
                                                       "chemical_potential": {"tolerance": 0.1}})
    with pytest.raises(ValueError, match="no 'chemical_potential' entry"):
        _check_solver_adapter(imp_index=0, imp_params={"solver": dict(_SOLVER, type="ctseg"),
                                                       "solver_chemical_potential": {"n_cycles": 10}})
