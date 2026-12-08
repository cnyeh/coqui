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
Helpers the impurity-solver adapters share for bringing a library's results to CoQuí's IAFT
meshes: evaluation of TRIQS Green's functions at Matsubara points, Hermitization, averaging over
degenerate blocks, and the rank-dependent random seed. TRIQS-only imports: no solver package is
needed to import it. The post-processing itself (self-energy, polarization) belongs to each
solver library.
"""

import numpy as np
import triqs.utility.mpi as mpi
from triqs.gfs import BlockGf, MeshImFreq, MeshDLR, make_gf_dlr


def seed_for_rank(base, rank=None):
  """
  The random seed of MPI rank ``rank`` (default: this rank) for a user-given base seed:
  ``(base + 928374 * rank) mod (2^31 - 1)``. The TRIQS solvers use an explicit seed unchanged
  on every rank.
  """
  rank = mpi.rank if rank is None else rank
  return (int(base) + 928374 * int(rank)) % (2**31 - 1)


# ---------------------------------------------------------------- TRIQS objects to arrays

def eval_on_points(g, n, stat, beta):
  """
  A Green's function on a DLR Matsubara mesh (or its DLR coefficients) at Matsubara integers.

  Parameters
  ----------
  g : triqs.gfs.Gf or BlockGf
      On ``MeshDLRImFreq`` or ``MeshDLR``; a ``BlockGf`` gives a list in block order.
  n : array of int
      Matsubara integers in CoQuí's convention ``iw = n pi / beta`` (odd for fermions, even for
      bosons), e.g. ``iaft.wn_mesh('f')``.
  stat : {"Fermion", "Boson"}
  beta : float

  Returns
  -------
  np.ndarray, shape ``(len(n),) + target_shape``, complex (or a list of them).
  """
  if isinstance(g, BlockGf):
    return [eval_on_points(gb, n, stat, beta) for _, gb in g]
  gd = g if isinstance(g.mesh, MeshDLR) else make_gf_dlr(g)
  n = np.asarray(n, dtype=np.int64)
  k = (n - 1) // 2 if stat == "Fermion" else n // 2
  uni = MeshImFreq(beta=beta, statistic=stat, n_iw=int(np.abs(k).max()) + 2)
  out = np.empty((len(n),) + tuple(g.target_shape), dtype=complex)
  for i, kk in enumerate(k):
    out[i] = gd(uni(int(kk)))
  return out


def eval_uniform_then_dlr(g, n, stat, beta, w_max, eps):
  """
  A Green's function on a uniform Matsubara mesh at Matsubara integers ``n``: read directly from
  the mesh where the point lies inside it, from a DLR of ``g`` beyond it.

  Sampling a noisy function (a Dyson self-energy) onto DLR nodes and interpolating back amplifies
  the noise between the nodes; the stored values never do. The DLR branch needs ``g`` to decay as
  ``1/iw``: pass the dynamic part of a self-energy, never one that still carries its constant, and
  a function smooth at the highest mesh frequencies (tail-fitted), since the DLR extrapolates
  from them.

  Parameters
  ----------
  g : triqs.gfs.Gf or BlockGf
      On ``MeshImFreq``; a ``BlockGf`` gives a list in block order.
  n : array of int
      Matsubara integers, ``iw = n pi / beta`` (odd for fermions, even for bosons).
  stat : {"Fermion", "Boson"}
  beta : float
  w_max, eps : float
      DLR controls of the extrapolation (``triqs.solver_utils.make_gf_dlr_imfreq``).

  Returns
  -------
  np.ndarray, shape ``(len(n),) + target_shape``, complex (or a list of them).
  """
  if isinstance(g, BlockGf):
    return [eval_uniform_then_dlr(gb, n, stat, beta, w_max, eps) for _, gb in g]
  from triqs.solver_utils import make_gf_dlr_imfreq
  n = np.asarray(n, dtype=np.int64)
  k = (n - 1) // 2 if stat == "Fermion" else n // 2
  k_first = next(iter(g.mesh)).index
  inside = (k >= k_first) & (k < k_first + len(g.mesh))
  out = np.empty((len(n),) + tuple(g.target_shape), dtype=complex)
  for i in np.where(inside)[0]:
    out[i] = g.data[int(k[i]) - k_first]
  if not inside.all():
    out[~inside] = eval_on_points(make_gf_dlr_imfreq(g, w_max=w_max, eps=eps), n[~inside], stat, beta)
  return out


def hermitize_matsubara(g, n_f):
  """
  Impose ``g_ab(iw) = conj(g_ba(-iw))`` on a matrix-valued Matsubara function.

  The exact Green's function and self-energy obey it; a Monte Carlo estimate of a matrix-valued
  block need not (the elements ``ab`` and ``ba`` carry independent noise), nor does a DLR
  extrapolation of one beyond its mesh, to rounding. The violation would pass into the next
  fermionic Weiss field of a self-consistent loop, and ``triqs_ctint`` rejects a Weiss field
  that is not Hermitian.

  Parameters
  ----------
  g : np.ndarray (len(n_f), d, d), complex
  n_f : array of int
      The Matsubara integers of the first axis; the mesh must contain ``-n`` for every ``n``.

  Returns
  -------
  np.ndarray (len(n_f), d, d), complex
  """
  n_f = np.asarray(n_f, dtype=np.int64)
  index = {int(n): i for i, n in enumerate(n_f)}
  if any(-int(n) not in index for n in n_f):
    raise ValueError("qmc_postproc::hermitize_matsubara: the Matsubara mesh is not symmetric about zero")
  mirror = np.array([index[-int(n)] for n in n_f])
  return 0.5 * (g + np.conj(np.swapaxes(g[mirror], 1, 2)))


# ---------------------------------------------------------------- degenerate groups

def average_blocks(arrays, groups):
  """Average per-block arrays (one per gf_struct block) over each group of blocks."""
  out = [np.array(a, copy=True) for a in arrays]
  for group in groups or []:
    avg = np.mean([out[int(b)] for b in group], axis=0)
    for b in group:
      out[int(b)] = avg.copy()
  return out
