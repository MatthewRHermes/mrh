#!/usr/bin/env python

import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy import linalg

from pyscf.pbc import gto, scf

from mrh.my_pyscf.pbc import mcpdft, mcscf
from mrh.my_pyscf.pbc.mcpdft import klaspdft_helper
from mrh.my_pyscf.pbc.mcpdft.klaspdft_transsym import (
    NeutralState, _kLASPDFTTransSymm, get_cell_phases,
)
from mrh.my_pyscf.pbc.mcscf import avas, mc_ao2mo_opt
from mrh.my_pyscf.pbc.util.wannier import get_wannier_orbs

# Author: Bhavnesh Jangid

# Test-1: The on-top pair density at random points equals that from the full 2-RDM.
# Test-2: LDA, GGA and hybrid energies equal the original kLAS-PDFT, in 1D and 2D and
#         with core orbitals. The full integrals and 2-RDM are never built.
# Test-3: With full exchange and correlation, the wave function part is the LAS energy.
# Test-4: A complex rotation of the active orbitals within the cells changes nothing.
# Test-5: Optimized KLASSCF(trans_sym=True) and KLASCI(trans_sym=True) objects.
# Test-6: Fully translated functionals, unequal cells and other roots raise errors.

chain = sheet = n2 = None


def make_h2(kmesh):
    cell = gto.Cell()
    cell.a = np.diag([3.0, 10.0 if kmesh[1] == 1 else 3.4, 10.0])
    cell.atom = "H 0 0 0; H 0.7 0.2 0"
    cell.basis = "sto-3g"
    cell.precision = 1e-8
    cell.ke_cutoff = 20
    cell.verbose = 0
    cell.build()
    kmf = scf.KRHF(cell, kpts=cell.make_kpts(kmesh, wrap_around=True)).density_fit()
    kmf.exxdiv = None
    kmf.max_cycle = 0
    kmf.kernel()
    return make_states(kmf, 2, ["H 1s"], np.asarray(kmf.mo_coeff))


def make_n2():
    """N2 with a pi active space; the cell is short along y so that py != pz."""
    cell = gto.Cell()
    cell.a = np.diag([4.0, 3.5, 10.0])
    cell.atom = "N 0 0 0; N 1.2 0 0"
    cell.basis = "sto-3g"
    cell.precision = 1e-8
    cell.ke_cutoff = 20
    cell.verbose = 0
    cell.build()
    kmf = scf.KRHF(cell, kpts=cell.make_kpts((2, 1, 1), wrap_around=True)).density_fit()
    kmf.exxdiv = None
    kmf.kernel()
    labels = ["N 2py", "N 2pz"]
    return make_states(kmf, 4, labels, avas.kernel(kmf, labels, minao=cell.basis)[2])


def make_states(kmf, ncas, labels, mo_coeff, seed=5):
    """The same product state as KLASCI and KLASSCF(trans_sym=True) objects.

    The CI vector is random and complex, so nothing relies on a converged state.
    """
    nk = len(kmf.kpts)
    kmesh = (nk, 1, 1) if nk != 6 else (2, 3, 1)
    args = kmf, ncas, (ncas // 2,) * 2
    old = mcscf.KLASCI(*args, kmesh=kmesh)
    new = mcscf.KLASSCF(*args, kmesh=kmesh, trans_sym=True)
    mo_coeff = np.array(old.localize_init_guess(labels, mo_coeff=np.asarray(mo_coeff)),
                        dtype=complex)
    rng = np.random.default_rng(seed)
    active = slice(old.ncore, old.ncore + ncas)
    for c in mo_coeff:
        # Complex orbitals without inversion symmetry between k and -k
        c[:, active] = c[:, active] @ random_unitary(rng, ncas, 0.2)
    ndet = new.get_init_guess_ci(mo_coeff)[0][0].shape
    ci = rng.standard_normal((2,) + ndet)
    ci = ci[0] + 1j * ci[1]
    ci /= np.linalg.norm(ci)
    new.mo_coeff = old.mo_coeff = mo_coeff
    # An overall phase per cell is allowed.
    new.ci = old.ci = [[ci * np.exp(1j * cell)] for cell in range(nk)]
    new.e_tot = old.e_tot = new.fixed_ci_energy(mo_coeff, new.ci)
    return old, new


def random_unitary(rng, n, size):
    x = rng.standard_normal((2, n, n))
    x = x[0] + 1j * x[1]
    return linalg.expm(size * (x - x.conj().T))


def setUpModule():
    global chain, sheet, n2
    chain = make_h2((4, 1, 1))
    sheet = make_h2((2, 3, 1))
    n2 = make_n2()


def tearDownModule():
    global chain, sheet, n2
    del chain, sheet, n2


def full_tensors_blocked():
    fail = Mock(side_effect=AssertionError("full active-space tensor"))
    return patch.multiple(mc_ao2mo_opt, build_cas_eris=fail,
                          transform_eri_kpts_to_wannier=fail)


def full_energies(las, functional):
    """Total and on-top energies from the original route."""
    pdft = mcpdft.KLASCI(las, functional, grids_level=0)
    return pdft.kernel()[:2]


class KnownValues(unittest.TestCase):

    def test_ontop_density(self):
        for old, new in (chain, sheet, n2):
            nk, n = old.nkpts, old.ncas
            active = old.mo_coeff[:, :, old.ncore:old.ncore + n]
            phase = get_wannier_orbs(old._scf, old.kmesh, active)[-1]
            points = 2 * np.random.default_rng(1).random((20, 3))  # Bohr, near an atom
            ao = old.cell.pbc_eval_gto("GTOval", points, kpts=old.kpts)
            orbitals = sum(ao[k] @ active[k] @ phase[k] for k in range(nk)) / np.sqrt(nk)
            casdm2 = klaspdft_helper.make_one_casdm2_klas(old)
            expected = .5 * np.einsum("gp,gq,gr,gs,pqrs->g", orbitals.conj(), orbitals,
                                      orbitals.conj(), orbitals, casdm2, optimize=True)
            state = NeutralState(*new.make_ref_casdm12(), get_cell_phases(new, active))
            density = state.ontop_density(orbitals.reshape(-1, nk, n))[0]
            self.assertGreater(abs(expected).max(), 1e-6)
            np.testing.assert_allclose(density, expected, rtol=1e-8,
                                       atol=1e-9 * abs(expected).max())

    def test_energies(self):
        for (old, new), functional in (
                (chain, "tPBE"), (chain, "tPBE0"), (sheet, "tLDA,VWN3"),
                (sheet, "tPBE0"), (n2, "tPBE"), (n2, "tPBE0")):
            with self.subTest(functional=functional, kmesh=old.kmesh, ncore=old.ncore):
                with full_tensors_blocked():
                    pdft = mcpdft.KLASSCF(new, functional, grids_level=0)
                    self.assertIsInstance(pdft, _kLASPDFTTransSymm)
                    e_tot, e_ot = pdft.kernel()[:2]
                e_ref, e_ot_ref = full_energies(old, functional)
                self.assertAlmostEqual(e_tot, e_ref, 9)
                self.assertAlmostEqual(e_ot, e_ot_ref, 9)
                self.assertAlmostEqual(pdft.e_mcscf, new.e_tot, 12)

    def test_wave_function_energy(self):
        for old, new in (chain, sheet, n2):
            for pdft in (mcpdft.KLASCI(old, "tPBE", grids_level=0),
                         mcpdft.KLASSCF(new, "tPBE", grids_level=0)):
                with patch.object(pdft.otfnal._numint, "rsh_and_hybrid_coeff",
                                  return_value=(0, 0, (1, 1))):
                    self.assertAlmostEqual(pdft.energy_mcwfn(), new.e_tot, 9)

    def test_active_rotation(self):
        """The orbitals and the CI vector are rotated by re-solving for the CI."""
        kmf, mo_coeff = chain[1]._scf, chain[1].mo_coeff
        rotated = mo_coeff @ random_unitary(np.random.default_rng(2), 2, 0.6)
        energies = []
        for mo in (mo_coeff, rotated):
            las = mcscf.KLASCI(kmf, 2, (1, 1), kmesh=chain[1].kmesh, trans_sym=True)
            las.conv_tol_grad = 1e-7
            las.kernel(mo)
            self.assertTrue(las.converged)
            pdft = mcpdft.KLASCI(las, "tPBE0", grids_level=0)
            pdft.kernel()
            energies.append((las.e_tot.real, pdft.e_tot, pdft.e_ot))
        np.testing.assert_allclose(energies[1], energies[0], atol=1e-6, rtol=0)

    def test_optimized_references(self):
        old, new = sheet
        las = mcscf.KLASSCF(new._scf, 2, (1, 1), kmesh=new.kmesh, trans_sym=True)
        with full_tensors_blocked():
            las.kernel(new.mo_coeff.copy())
            self.assertTrue(las.converged)
            pdft = mcpdft.KLASSCF(las, "tPBE0", grids_level=0)
            pdft.kernel()
        fixed = mcscf.KLASCI(new._scf, 2, (1, 1), kmesh=new.kmesh)
        fixed.mo_coeff, fixed.ci, fixed.e_tot = las.mo_coeff, las.ci, las.e_tot
        np.testing.assert_allclose((pdft.e_tot, pdft.e_ot),
                                   full_energies(fixed, "tPBE0"), atol=1e-9, rtol=0)
        # The reference is not changed, and new orbitals and CI vectors are used.
        self.assertFalse(hasattr(las, "otfnal"))
        pdft.kernel(mo_coeff=new.mo_coeff, ci0=new.ci)
        np.testing.assert_allclose((pdft.e_tot, pdft.e_ot),
                                   full_energies(old, "tPBE0"), atol=1e-9, rtol=0)

    def test_errors(self):
        new = chain[1]
        with self.assertRaisesRegex(NotImplementedError, "gradient"):
            mcpdft.KLASSCF(new, "ftPBE", grids_level=0).kernel()
        pdft = mcpdft.KLASSCF(new, "tPBE", grids_level=0)
        with self.assertRaisesRegex(ValueError, "one root"):
            pdft.make_one_casdm1s(state=1)
        ci = [[c.copy()] for c, in new.ci]
        ci[1][0] = ci[1][0][::-1]
        with self.assertRaisesRegex(ValueError, "differs from cell"):
            pdft.kernel(ci0=ci)
        with self.assertRaisesRegex(TypeError, "existing KLASCI"):
            mcpdft.KLASCI(new, "tPBE")
        self.assertNotIsInstance(mcpdft.KLASCI(chain[0], "tPBE"), _kLASPDFTTransSymm)


if __name__ == "__main__":
    unittest.main()
