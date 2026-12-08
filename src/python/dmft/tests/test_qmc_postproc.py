"""
Helpers shared by the impurity-solver adapters (coqui.dmft.qmc_postproc), on small hand-built inputs.
Serial: python -m pytest <this file> -v     (from outside the repository)
MPI:    mpirun -n 2 python -m pytest <this file> -v
"""
import numpy as np
import pytest

pytest.importorskip("triqs", reason="triqs is required for dmft tests")

from triqs.gfs import Gf, MeshImFreq, iOmega_n, inverse
from coqui.dmft.qmc_postproc import average_blocks, eval_uniform_then_dlr


def test_average_blocks():
  """average_blocks replaces every block of a group by the group mean and always returns copies.

  Setup: three (1, 1) arrays a, b, c.

  Cases:
    1. groups [[0, 2]]: blocks 0 and 2 become (a + c)/2, block 1 is b.
    2. groups None: the values are unchanged and the outputs are not the input objects (the callers
       subtract from them in place).
  """
  arrays = [np.array([[1.0]]), np.array([[2.0]]), np.array([[5.0]])]
  out = average_blocks(arrays=arrays, groups=[[0, 2]])
  assert np.allclose(out[0], 3.0) and np.allclose(out[1], 2.0) and np.allclose(out[2], 3.0)
  same = average_blocks(arrays=arrays, groups=None)
  assert all(np.allclose(x, y) and x is not y for x, y in zip(same, arrays))


def test_eval_uniform_then_dlr():
  """eval_uniform_then_dlr reads the stored values inside the uniform mesh and the DLR of g beyond it.

  Setup: one-pole G = 1/(iw - 0.3) on a uniform mesh of n_iw = 40 (beta 10).

  Cases:
    1. Points inside the mesh (negative ones included) are the stored values exactly.
    2. Points beyond it come from the DLR of G (w_max 2, whose nodes the mesh must cover) and match the
       pole within 1e-8.
  """
  mesh = MeshImFreq(beta=10.0, statistic="Fermion", n_iw=40)
  g = Gf(mesh=mesh, target_shape=(1, 1))
  g << inverse(iOmega_n - 0.3)
  n_inside = np.array([-5, -1, 1, 5, 79])                      # iw = n pi / beta, odd n; 79 -> k = 39 (last point)
  n_beyond = np.array([81, 101, 121])
  got_in = eval_uniform_then_dlr(g=g, n=n_inside, stat="Fermion", beta=10.0, w_max=2.0, eps=1e-10)
  for i, nn in enumerate(n_inside):
    assert got_in[i, 0, 0] == g.data[(nn - 1) // 2 + 40, 0, 0]
  got_out = eval_uniform_then_dlr(g=g, n=n_beyond, stat="Fermion", beta=10.0, w_max=2.0, eps=1e-10)
  exact = 1.0 / (1j * np.pi * n_beyond / 10.0 - 0.3)
  assert np.allclose(got_out[:, 0, 0], exact, atol=1e-8)
