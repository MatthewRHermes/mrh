"""
Check kLAS-to-LAS energy preservation for an H2 chain.
"""

import copy
import unittest

import numpy as np
from scipy.linalg import expm
from pyscf import lib
from pyscf.pbc import gto, scf

from mrh.my_pyscf.pbc import mcscf
from mrh.my_pyscf.pbc.mcscf import avas
from mrh.my_pyscf.pbc.util.klas_to_las import unpack_klas, unpack_orbitals


class KnownValuesKLASToLASEnergies(unittest.TestCase):

    def check_mesh(self, nk, charges=()):
        cell = gto.Cell()
        cell.a = np.diag([4.0, 10.0, 10.0])
        cell.atom = "H 0.0 0.0 0.0; H 1.5 0.0 0.0"
        cell.basis = "6-31G"
        cell.unit = "Angstrom"
        cell.precision = 1e-10
        cell.verbose = lib.logger.QUIET
        cell.build()

        kmesh = (nk, 1, 1)
        kmf = scf.KRHF(cell, kpts=cell.make_kpts(kmesh, wrap_around=True)).density_fit()
        kmf.exxdiv = None
        kmf.conv_tol = 1e-10
        kmf.kernel()
        self.assertTrue(kmf.converged)

        mo_avas = np.asarray(
            avas.kernel(kmf, ["H 1s"], minao=cell.basis)[2], dtype=complex,
        ).reshape(nk, cell.nao_nr(), -1)

        klas = mcscf.KLASSCF(kmf, 2, (1, 1), kmesh=kmesh)
        mo_guess = klas.localize_init_guess(["H 1s"], mo_coeff=mo_avas,
                                            stabilize_virtuals=True)
        klas.conv_tol_grad = 1e-6
        klas.max_cycle_macro = 100
        klas.kernel(mo_coeff=mo_guess,)
        self.assertTrue(klas.converged)

        mo, ham, ci, las = unpack_klas(klas)
        self.assertAlmostEqual(klas.e_tot.real, las.e_tot / nk, delta=1e-8)
        las.kernel(mo_coeff=mo, ci0=ci)
        
        self.assertTrue(las.converged)
        self.assertAlmostEqual(klas.e_tot.real, las.e_tot / nk, delta=1e-8)

        for charge in charges:
            with self.subTest(nk=nk, charge=charge):
                charged = mcscf.KLASSCF(kmf, 2, (1, 1), kmesh=kmesh, charge=charge)
                charged.conv_tol_grad = 1e-6
                charged.max_cycle_macro = 100
                charged.kernel(mo_coeff=klas.mo_coeff.copy())
                self.assertTrue(charged.converged)
                self.check_charged_supercell(charged)

    def check_charged_supercell(self, charged):
        mo, _, ci, las = unpack_klas(charged)
        nk = charged.nkpts
        self.assertEqual(las.mol.nelectron, 2 * nk - charged.charge)
        self.assertEqual(las.mol.spin, charged.charged_spin)
        reference = las.e_tot
        self.assertAlmostEqual(reference / nk, charged.e_tot.real, delta=1e-8)

        # Measure a shared active-virtual rotation in the molecular evaluator.
        # The same real generator at every k preserves the real Wannier gauge.
        generator = np.zeros(charged.mo_coeff.shape[-2:])
        generator[2, 0] = 1.0
        generator[0, 2] = -1.0
        displaced = copy.copy(charged)
        step = 1e-5
        energies = []
        for sign in (1, -1):
            displaced.mo_coeff = charged.mo_coeff @ expm(sign * step * generator)
            mo_displaced = unpack_orbitals(displaced, real_tol=1e-4)
            energies.append(las.energy_elec(mo_coeff=mo_displaced, ci=ci))
        finite_gradient = (energies[0] - energies[1]) / (2 * step * nk)
        analytic_gradient = np.sum(charged.get_grad_orb() * generator).real / nk
        self.assertAlmostEqual(finite_gradient, analytic_gradient, delta=2e-8)
        self.assertLess(abs(finite_gradient), 5e-6)

        las.kernel(mo_coeff=mo, ci0=ci)
        self.assertTrue(las.converged)
        if nk == 1:
            self.assertAlmostEqual(las.e_tot, reference, delta=1e-8)
        else:
            self.assertLessEqual(las.e_tot, reference + 1e-8)

    def test_charged_minima_and_supercell_energy(self):
        for nk in (1, 3):
            self.check_mesh(nk, charges=(1, -1))

    def test_one_kpoint_matches_synchronous_lasscf(self):
        self.check_mesh(1)

    def test_two_kpoints_match_synchronous_lasscf(self):
        self.check_mesh(2)

    def test_three_kpoints_match_synchronous_lasscf(self):
        self.check_mesh(3)

    def test_five_kpoints_match_synchronous_lasscf_slow(self):
        self.check_mesh(5)


if __name__ == '__main__':
    unittest.main()
