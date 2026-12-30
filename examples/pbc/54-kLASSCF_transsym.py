#!/usr/bin/env python
"""Translation-symmetric k-LASSCF and k-LAS-PDFT for a hydrogen chain.

KLASSCF(..., trans_sym=True) shares one CI vector between all cells, so the full
(nk*ncas)**4 active integrals and 2-RDM are never built. The example compares the
k-LASSCF and tPBE energies with the ordinary KLASSCF.

It needs one root, equal neutral cells and kmf.exxdiv = None.
"""

# Author: Bhavnesh Jangid

import time

import numpy as np
from pyscf import lib
from pyscf.pbc import gto, scf

from mrh.my_pyscf.pbc import mcpdft, mcscf
from mrh.my_pyscf.pbc.mcscf import avas

cell = gto.Cell()
cell.a = np.diag([3.0, 10.0, 10.0])
cell.atom = "H 0 0 0; H 0.74 0 0"
cell.basis = "6-31g"
cell.unit = "Angstrom"
cell.precision = 1e-8
cell.ke_cutoff = 30
cell.verbose = lib.logger.WARN
cell.build()

kmesh = (4, 1, 1)
kmf = scf.KRHF(cell, kpts=cell.make_kpts(kmesh, wrap_around=True)).density_fit()
kmf.exxdiv = None
kmf.kernel()

mo_avas = np.asarray(avas.kernel(kmf, ["H 1s"], minao=cell.basis)[2])

results = {}
for trans_sym in (True, False):
    start = time.time()
    las = mcscf.KLASSCF(kmf, 2, (1, 1), kmesh=kmesh, trans_sym=trans_sym)
    las.kernel(las.localize_init_guess(["H 1s"], mo_coeff=mo_avas))
    if not las.converged:
        raise RuntimeError(f"k-LASSCF with trans_sym={trans_sym} did not converge")
    t_las = time.time() - start

    start = time.time()
    pdft = mcpdft.KLASSCF(las, "tPBE", grids_level=2)
    pdft.kernel()
    results[trans_sym] = (las.e_tot.real, pdft.e_tot, t_las, time.time() - start)

print(f"\n{'Energies (Ha/cell)':18s}  {'k-LASSCF':>16s}  {'tPBE':>16s}  {'Time (s)':>12s}")
for trans_sym, (e_las, e_pdft, t_las, t_pdft) in results.items():
    print(f"trans_sym={str(trans_sym):8s}  {e_las:16.10f}  {e_pdft:16.10f}"
          f"  {t_las:5.1f} {t_pdft:6.1f}")

np.testing.assert_allclose(results[True][:2], results[False][:2], atol=1e-7, rtol=0)
