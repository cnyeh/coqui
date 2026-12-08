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
Impurity-solver interface of the DMFT package.

The GW+EDMFT workflow builds an ``ImpurityProblem`` (CoQuí-native arrays on the crystal IAFT
meshes) from the input alone and receives an ``ImpurityResult`` (native arrays the loop
consumes). In between stands a solver adapter, selected by the ``type`` of the solver block: it
translates the problem for one impurity-solver library, calls the library, and translates the
result back. The library is what solves the problem; the adapter neither checks nor adapts the
problem for it. This module defines the two data classes and the registry of adapters; the
adapter protocol is stated above ``_REGISTERED_ADAPTERS``.
"""
import importlib
from dataclasses import dataclass, field

import numpy as np

__all__ = ['ImpurityProblem', 'ImpurityResult', 'register_solver_adapter', 'get_solver_adapter']

def _norb_of(gf_struct):
  """Orbitals per spin from ``gf_struct`` (block names ``<spin>_<k>``); both spins must agree."""
  counts = {}
  for name, size in gf_struct:
    spin = name.split('_', 1)[0]
    counts[spin] = counts.get(spin, 0) + int(size)
  if len(set(counts.values())) != 1:
    raise ValueError(f"solver_api::_norb_of: per-spin orbital counts differ: {counts}")
  return next(iter(counts.values()))


def _nw_b_pos(iaft):
  """Length of the non-negative bosonic half mesh, as the ``*_data`` arrays use it."""
  return iaft.nw_b // 2 if iaft.nw_b % 2 == 0 else iaft.nw_b // 2 + 1


@dataclass
class ImpurityProblem:
  """
  The impurity problem in CoQuí's conventions (Hartree, product basis), as the workflow builds
  it from the input; it does not depend on the backend that will solve it.

  Array names carry their dimensions as a suffix: ``w`` Matsubara frequency, ``s`` spin,
  ``a``..``d`` Wannier orbitals. Every array is a NumPy array on the sampling meshes of ``iaft``.

  Attributes
  ----------
  gf_struct : list of (str, int)
      Block structure of the impurity, block names ``<spin>_<k>``.
  iaft : IAFT
      Imaginary-axis transform of the crystal; every array below lives on its sampling meshes.
      Its ``beta`` is the inverse temperature of the problem (``problem.beta``).
  dlr_wmax, dlr_eps : float
      Cutoff and accuracy of the DLR mesh of the impurity problem.
  h0_sab : ndarray, (2, norb, norb)
      One-body Hamiltonian per spin.
  delta_wsab : ndarray, (nw_f, 2, norb, norb)
      Hybridization on ``iaft.wn_mesh('f')``.
  v_abcd : ndarray, (norb, norb, norb, norb)
      Bare Coulomb interaction.
  u_weiss_wabcd : ndarray, (nw_b_pos, norb, norb, norb, norb)
      Retarded part of the bosonic Weiss field on the non-negative half of ``iaft.wn_mesh('b')``;
      the full static interaction is ``v_abcd + u_weiss_wabcd[0]``.
  target_density : float
      Local density the impurity chemical-potential search aims at.
  degenerate_blk : list of index groups, optional
      Degenerate groups of ``gf_struct`` blocks the backend symmetrizes over.
  mu_shift : float
      Subtracted from ``h0_sab`` by the backend. The chemical-potential search sets it in
      place, so after the search the problem carries the shift the production solve used.
  real_hamiltonian : bool
      The ``real_hamiltonian`` key of the impurity block. ``True``: the problem is the real one,
      i.e. the imaginary parts of ``h0_sab``, of the hybridization in imaginary time and of the
      interactions are not part of it and are dropped when the problem is converted for the
      backend. ``False``: the arrays are the problem as they stand, complex, and go to the
      solver library as they are.
  h_int : str
      The ``h_int`` key of the impurity block, the form of the static interaction built from
      ``v_abcd``: ``"density"`` (its density-density part), ``"kanamori"`` (density-density,
      spin flip and pair hopping) or ``"full"`` (the whole tensor).
  screen_j : bool
      The ``screen_j`` key of the impurity block: keep the retarded exchange in the same-spin
      channel of the density-density retarded interaction.
  """
  gf_struct: list
  iaft: object
  dlr_wmax: float
  dlr_eps: float
  h0_sab: np.ndarray
  delta_wsab: np.ndarray
  v_abcd: np.ndarray
  u_weiss_wabcd: np.ndarray
  target_density: float
  degenerate_blk: object = None
  mu_shift: float = 0.0
  real_hamiltonian: bool = True
  h_int: str = "density"
  screen_j: bool = False

  def __post_init__(self):
    self.gf_struct = [(str(name), int(size)) for name, size in self.gf_struct]
    norb = _norb_of(self.gf_struct)
    expected = {
      "h0_sab": (2, norb, norb),
      "delta_wsab": (self.iaft.nw_f, 2, norb, norb),
      "v_abcd": (norb,) * 4,
      "u_weiss_wabcd": (_nw_b_pos(self.iaft),) + (norb,) * 4,
    }
    for name, shape in expected.items():
      got = np.shape(getattr(self, name))
      if got != shape:
        raise ValueError(f"solver_api::ImpurityProblem: {name} has shape {got}, expected {shape}")
    if 0 not in set(int(n) for n in self.iaft.wn_mesh('b')):
      raise ValueError("solver_api::ImpurityProblem: nu = 0 must be on the bosonic mesh")

  @property
  def beta(self):
    return float(self.iaft.beta)

  @property
  def norb(self):
    return _norb_of(self.gf_struct)


@dataclass
class ImpurityResult:
  """
  Impurity results as NumPy arrays on the meshes of the problem's ``iaft``.

  Backend-native objects (e.g. TRIQS Green's functions, operators) go into
  ``solver_data``. 

  Attributes
  ----------
  orbital_occupations : dict of str -> ndarray, (size,)
      Occupation of every orbital, per ``gf_struct`` block.
  density : float
      Total impurity density.
  Sigma_infty : list of ndarray, (size, size) per block, or None
      Static part of the self-energy.
  Sigma_iw_data : list of ndarray, (nw_f, size, size) per block, or None
      Dynamic self-energy on ``iaft.wn_mesh('f')``, without ``Sigma_infty``.
  G_iw_data : list of ndarray, (nw_f, size, size) per block, or None
      Impurity Green's function on ``iaft.wn_mesh('f')``.
  Pi_iw_data : list of one ndarray, (nw_b_pos, norb, norb), or None
      Density-density impurity polarization, spin-summed, on the non-negative bosonic half
      mesh. Optional: a backend that measured no density correlator leaves it None, and the
      workflow then requires ``screen_type = "rpa"``.
  W_iw_data : list of one ndarray, (nw_b_pos, norb, norb), or None
      Impurity screened interaction without the bare interaction; given together with
      ``Pi_iw_data``.
  diagnostics : dict
      Small h5-writable values (average sign, perturbation order, restart flags, ...). Their
      names differ between backends, so they are written to ``impurity_{i}/solver_native_output/``,
      the group every solve replaces as a whole, never to ``results/``.
  solver_data : dict
      Backend-native objects of this solve, written to ``impurity_{i}/solver_native_output/``.
  """
  orbital_occupations: dict
  density: float
  Sigma_infty: object = None
  Sigma_iw_data: object = None
  G_iw_data: object = None
  Pi_iw_data: object = None
  W_iw_data: object = None
  diagnostics: dict = field(default_factory=dict)
  solver_data: dict = field(default_factory=dict)

  def __post_init__(self):
    if (self.Pi_iw_data is None) != (self.W_iw_data is None):
      raise ValueError("solver_api::ImpurityResult: Pi_iw_data and W_iw_data must be given "
                       "together (both or neither)")
    fermionic = [self.Sigma_infty is None, self.Sigma_iw_data is None, self.G_iw_data is None]
    if any(fermionic) and not all(fermionic):
      raise ValueError("solver_api::ImpurityResult: Sigma_infty, Sigma_iw_data and G_iw_data "
                       "must be given together (all or none)")

  @property
  def occupations_only(self):
    """
    True for the result of a occupations-only solve: occupations and density, no Sigma, G, Pi, W.
    """
    return self.Sigma_iw_data is None

  def validate(self, problem):
    """
    Validate the shapes of the result's arrays against the problem's structure. 
    """
    names = [name for name, _ in problem.gf_struct]
    if set(self.orbital_occupations) != set(names):
      raise ValueError(f"solver_api::ImpurityResult: orbital_occupations keys "
                       f"{sorted(self.orbital_occupations)} differ from the blocks {names}")
    for name, size in problem.gf_struct:
      if np.shape(self.orbital_occupations[name]) != (size,):
        raise ValueError(f"solver_api::ImpurityResult: orbital_occupations[{name!r}] has shape "
                         f"{np.shape(self.orbital_occupations[name])}, expected ({size},)")
    if self.occupations_only:
      return
    nw_f = problem.iaft.nw_f
    for key, lead in (("Sigma_infty", ()), ("Sigma_iw_data", (nw_f,)), ("G_iw_data", (nw_f,))):
      blocks = getattr(self, key)
      if len(blocks) != len(problem.gf_struct):
        raise ValueError(f"solver_api::ImpurityResult: {key} has {len(blocks)} blocks, "
                         f"expected {len(problem.gf_struct)}")
      for blk, (_, size) in zip(blocks, problem.gf_struct):
        if np.shape(blk) != lead + (size, size):
          raise ValueError(f"solver_api::ImpurityResult: {key} block has shape {np.shape(blk)}, "
                           f"expected {lead + (size, size)}")
    if self.Pi_iw_data is not None:
      norb = problem.norb
      shape = (_nw_b_pos(problem.iaft), norb, norb)
      for key in ("Pi_iw_data", "W_iw_data"):
        blocks = getattr(self, key)
        if len(blocks) != 1 or np.shape(blocks[0]) != shape:
          raise ValueError(f"solver_api::ImpurityResult: {key} must be one array of shape "
                           f"{shape}")

  def solver_agnostic_results(self):
    """
    The backend-independent results the GW+EDMFT loop needs to proceed, as one flat dict:
    occupations, density, the self-energy, Green's function, polarization and screened interaction
    (``Sigma_infty``, ``Sigma_iw_data``, ``G_iw_data``, ``Pi_iw_data``, ``W_iw_data``; ``None``
    where the backend returned nothing, so that the absence is explicit). Every backend returns
    the same keys, so writing them key by key into ``results/`` leaves nothing of an earlier
    solve behind. ``diagnostics`` and ``solver_data`` are not included (see ``solver_native_output``).

    Raises
    ------
    ValueError
        For an occupations-only result (the chemical-potential search reads ``density`` directly).
    """
    if self.occupations_only:
      raise ValueError("solver_api::ImpurityResult.solver_agnostic_results: an occupations-only "
                       "result has no solver-agnostic arrays to merge")
    out = {"orbital_occupations": self.orbital_occupations, "density": float(self.density)}
    for key in ("Sigma_infty", "Sigma_iw_data", "G_iw_data", "Pi_iw_data", "W_iw_data"):
      out[key] = getattr(self, key)
    return out

  def solver_native_output(self):
    """
    What is specific to the backend, as one flat dict for ``impurity_{i}/solver_native_output/``:
    ``solver_data`` and ``diagnostics``, without the entries whose value is None.

    Raises
    ------
    ValueError
        A name used by both.
    """
    shared = sorted(set(self.solver_data) & set(self.diagnostics))
    if shared:
      raise ValueError(f"solver_api::ImpurityResult.solver_native_output: {shared} are in both "
                       f"solver_data and diagnostics")
    out = {**self.solver_data, **self.diagnostics}
    return {key: value for key, value in out.items() if value is not None}     # h5 cannot store None


# Solver adapters by name, as the ``type`` of a solver block selects them. An adapter is the
# CoQuí side of one impurity-solver library: it converts an ``ImpurityProblem`` into the
# library's containers, calls the library's solver, and converts what the library returns into
# an ``ImpurityResult``. It solves nothing itself and keeps no state between two calls. It is
# any object, usually a module, with the function
#
#     solve(problem, solver_params, *, chkpt=None, solver_output=None) -> ImpurityResult
#
# and, when the library can run the cheap solve of the impurity chemical-potential search,
#
#     solve_occupations(problem, solver_params, search_params, *, chkpt=None,
#                       solver_output=None) -> ImpurityResult
#
# with
#
#   problem        the ``ImpurityProblem``. The adapter hands it to the library as it is; an input
#                  the library does not support is the library's to reject.
#   solver_params  the ``solver`` table of the impurity block without its ``type``: the
#                  parameters of the library.
#   search_params  the ``solver_chemical_potential`` table of the impurity block (possibly
#                  empty): what ``solve_occupations`` changes with respect to ``solver_params``.
#   chkpt          ``None``, or ``{"h5", "impurity", "iteration", "save"}``: where the adapter
#                  may read and write its own state for this solve (CT-SEG: the Monte Carlo
#                  configurations under ``impurity_{i}/``). It never writes into ``results/``.
#   solver_output  where the console output of the library's solve goes: ``None`` leaves it on
#                  the console, a path appends it to that file (``os.devnull`` discards it).
#
# Both are collective over the MPI ranks. ``solve`` returns the self-energy, the Green's function
# and, if the library measures the density correlator, the polarization; ``solve_occupations``
# returns the occupations, the density and the diagnostics only. The workflow reads the presence
# of ``solve_occupations`` as the ability to run the search, and raises when a ``screen_type``
# other than ``"rpa"`` meets a result without polarization.
_REGISTERED_ADAPTERS = {}

# Shipped adapters: name -> (module, Python package of the solver library). A module is imported
# only when its name is selected, so that ``coqui.dmft`` loads without the solver libraries.
_SHIPPED_ADAPTERS = {
  "ctseg": ("coqui.dmft.ctseg.ctseg_adapter", "triqs_ctseg"),
  "ctint": ("coqui.dmft.ctint.ctint_adapter", "triqs_ctint"),
  "cthyb": ("coqui.dmft.cthyb.cthyb_adapter", "triqs_cthyb"),
}


def _registered_solver_adapters():
  """The names ``solver.type`` accepts: the shipped adapters and the registered ones."""
  return sorted(set(_SHIPPED_ADAPTERS) | set(_REGISTERED_ADAPTERS))


def register_solver_adapter(name, adapter):
  """
  Register a solver adapter under the name that ``solver.type`` selects it by.

  Parameters
  ----------
  name : str
      The registry name, e.g. ``"mine"`` for ``type = "mine"``.
  adapter : module or object
      Anything with a callable ``solve`` (and optionally ``solve_occupations``) of the signature
      given above ``_REGISTERED_ADAPTERS``.

  Raises
  ------
  TypeError
      ``adapter`` has no callable ``solve``.
  """
  if not callable(getattr(adapter, "solve", None)):
    raise TypeError(f"solver_api::register_solver_adapter: {adapter!r} has no solve function")
  _REGISTERED_ADAPTERS[name] = adapter


def get_solver_adapter(name):
  """
  The solver adapter registered under ``name``.

  Parameters
  ----------
  name : str
      The ``type`` of a solver block: ``"ctseg"``, ``"ctint"``, ``"cthyb"``, or a name added with
      ``register_solver_adapter``.

  Returns
  -------
  module or object
      With ``solve`` and, if the library supports it, ``solve_occupations``.

  Raises
  ------
  ValueError
      A name that is not registered (the message lists the registered names).
  ImportError
      A shipped adapter whose solver library cannot be imported (the message names it).
  """
  if name in _REGISTERED_ADAPTERS:
    return _REGISTERED_ADAPTERS[name]
  if name not in _SHIPPED_ADAPTERS:
    raise ValueError(f"solver_api::get_solver_adapter: unknown solver type {name!r}; registered: "
                     f"{_registered_solver_adapters()} (register_solver_adapter adds one)")
  module_name, package = _SHIPPED_ADAPTERS[name]
  try:
    return importlib.import_module(module_name)
  except ImportError as error:
    raise ImportError(f"solver_api::get_solver_adapter: cannot import the adapter {name!r} "
                      f"({module_name}): {error}. It requires the Python package "
                      f"'{package}'.") from error
