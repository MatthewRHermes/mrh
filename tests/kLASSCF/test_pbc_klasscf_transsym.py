#!/usr/bin/env python

import gc
import sys
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy import linalg

from pyscf import lib
from pyscf.pbc import gto, scf
from pyscf.pbc.lib import kpts_helper

from mrh.my_pyscf.pbc.mcscf import klasscf_transsym, mc_ao2mo_opt
from mrh.my_pyscf.pbc.mcscf.klasscf import (
    PBCLASSCFNoSymm, _fixed_ci_energies, kLASSCF,
)
from mrh.my_pyscf.pbc.mcscf.klasscf_transsym import PBCLASSCFTransSymm, fragment_cumulant
from mrh.my_pyscf.pbc.mcscf.mc_ao2mo_opt import (
    _BlockStore, SummedERIs, build_fragment_eris, build_summed_paaa,
)

# Author: Bhavnesh Jangid

# Test-1: The class validates the reference cell and starts from one root.
# Test-2: Several roots, a charged cell, and unequal cells are rejected.
# Test-3: Unfinished methods raise instead of using full-tensor parent code.
# Test-4: kLASSCF selects the class from trans_sym.
# Test-5: The one-cell integrals equal every diagonal cell block of get_h2cas.
# Test-6: The fixed-CI energy equals the full-tensor energy, for complex
#         orbitals and CI, with and without core orbitals. exxdiv is rejected.
# Test-7: CI vectors may differ between cells only by a phase.
# Test-8: The packed variables span the same rotations as the full class, and
#         give the same dot products when all cells have equal CI.
# Test-9: The CI gradient equals the full-tensor gradient in every cell.
# Test-10: The orbital gradient and packed gradient equal the full-tensor ones,
#          with and without core orbitals.
# Test-11: The momentum-summed integrals and their orbital derivative equal
#          brute-force sums, also for DF rows with negative sign.
# Test-12: The one-cell transition densities equal finite differences and the
#          full-tensor ones; the full transition cumulant is zero between cells.
# Test-13: The orbital change of the one-cell integrals equals the full one.
# Test-14: The Hessian-vector product equals the full-tensor one, with and
#          without core orbitals, for all sectors and mixed directions.
# Test-15: Gradient and Hessian equal finite differences of the energy.
# Test-16: The two-momentum integrals of the Hessian diagonal equal brute-force
#          sums, also for DF rows with negative sign.
# Test-17: The Hessian diagonal equals the full-tensor one (external, CI) and
#          the diagonal of the Hessian-vector product (active-active).
# Test-18: The CI guess equals the full-tensor guess for every guess type.
# Test-19: The optimizer converges to the full-tensor energy, starting without
#          CI vectors, and the full class confirms a zero gradient.
# Test-20: Integrals kept fully or partly on disk give the same Hessian.
# Test-21: The optimizer holds the Hessian integrals of one keyframe at a time.
# Test-22: The optimizer builds the core Hamiltonian once, and keeps one that
#          was set by the user.

kmf = None
kmesh = (3, 1, 1)


def setUpModule():
    global kmf
    cell = gto.Cell()
    cell.a = np.diag([3.0, 10.0, 10.0])
    cell.atom = "H 0 0 0; H 0.74 0 0"
    cell.basis = "sto-3g"
    cell.unit = "Angstrom"
    cell.precision = 1e-8
    cell.ke_cutoff = 20
    cell.verbose = 0
    cell.build()
    kmf = scf.KRHF(cell, kpts=cell.make_kpts(kmesh, wrap_around=True)).density_fit()
    kmf.exxdiv = None
    kmf.max_cycle = 0
    kmf.kernel()


def tearDownModule():
    global kmf
    del kmf


def make_las(**kwargs):
    return PBCLASSCFTransSymm(kmf, 2, (1, 1), kmesh=kmesh, **kwargs)


def random_mos(mf, seed=1):
    """Mix all orbitals by a different complex unitary at each k-point."""
    rng = np.random.default_rng(seed)
    mos = []
    for c in mf.mo_coeff:
        x = rng.standard_normal((2, c.shape[1], c.shape[1]))
        x = x[0] + 1j * x[1]
        mos.append(c @ linalg.expm(0.3 * (x - x.conj().T)))
    return np.asarray(mos)


def random_ci(ncas, rng):
    """Same random complex CI vector for all cells: (1a,1b) singlet or (1a,0b)."""
    if ncas == 2:
        x = rng.standard_normal((2, 2, 2))
        c = x[0] + 1j * x[1]
        c = c + c.T
    else:
        c = np.ones((1, 1), dtype=complex)
    c /= np.linalg.norm(c)
    return [[c.copy()] for _ in range(np.prod(kmesh))]


class KnownValues(unittest.TestCase):

    def test_reference_cell(self):
        las = make_las(ref_cell=1)
        self.assertIsInstance(las, PBCLASSCFNoSymm)
        self.assertTrue(las.trans_sym)
        self.assertEqual(las.ref_cell, 1)
        with self.assertRaisesRegex(ValueError, "ref_cell"):
            make_las(ref_cell=3)

    def test_rejects_unsupported_states(self):
        las = make_las()
        with self.assertRaisesRegex(NotImplementedError, "one root"):
            las.state_average_([0.5, 0.5])
        las.weights = [0.5, 0.5]
        with self.assertRaisesRegex(NotImplementedError, "one root"):
            las.check_trans_symm()

        las = make_las()
        las.charge = 1
        with self.assertRaisesRegex(ValueError, "charged cell"):
            las.check_trans_symm()

        las = make_las()
        las.nelecas_sub[1] = (2, 0)
        with self.assertRaisesRegex(ValueError, "active-electron"):
            las.check_trans_symm()

        las = make_las()
        las.fciboxes[1].fcisolvers[0].smult = 3
        with self.assertRaisesRegex(ValueError, "spin multiplicity"):
            las.check_trans_symm()

    def test_unfinished_methods_raise(self):
        las = make_las()
        for name in ("lassi", "get_h2cas", "h1e_for_las",
                     "make_casdm2"):
            with self.subTest(name), self.assertRaisesRegex(NotImplementedError, name):
                getattr(las, name)()

    def test_factory(self):
        las = kLASSCF(kmf, 2, (1, 1), kmesh=kmesh, trans_sym=True, ref_cell=1)
        self.assertIs(type(las), PBCLASSCFTransSymm)
        self.assertEqual(las.ref_cell, 1)
        with self.assertRaisesRegex(ValueError, "ref_cell"):
            kLASSCF(kmf, 2, (1, 1), kmesh=kmesh, trans_sym=True, ref_cell=3)
        for charge in (1, -1):
            with self.assertRaisesRegex(ValueError, "trans_sym=False"):
                kLASSCF(kmf, 2, (1, 1), kmesh=kmesh, trans_sym=True, charge=charge)

        old = kLASSCF(kmf, 2, (1, 1), kmesh=kmesh)
        self.assertIs(type(old), PBCLASSCFNoSymm)
        self.assertIsNone(old.ref_cell)

    def test_fragment_integrals(self):
        mo = random_mos(kmf)
        old = kLASSCF(kmf, 2, (1, 1), kmesh=kmesh)
        full = old.get_h2cas(mo)
        for cell in range(3):
            h2 = make_las(ref_cell=cell).get_h2frag(mo)
            s = slice(2 * cell, 2 * cell + 2)
            np.testing.assert_allclose(h2, full[s, s, s, s], atol=1e-11)

    def _negative_model(self, nao):
        """Low-dimensional DF has rows with negative sign; use a model of it."""
        cell, kpts, naux = kmf.cell, kmf.kpts, 5
        rng = np.random.default_rng(2)
        x = rng.standard_normal((2, 3, 3, naux, nao, nao))
        factors = x[0] + 1j * x[1]

        class ModelDF:
            _cderi = True
            blockdim = 240

            def sr_loop(self, pair, *args):
                i, j = (int(np.argmin(np.linalg.norm(kpts - k, axis=1))) for k in pair)
                block = factors[i, j].reshape(naux, -1)
                yield block[:3].real, block[:3].imag, 1
                yield block[3:].real, block[3:].imag, -1

        df = ModelDF()
        df.cell = cell
        mc = SimpleNamespace(_scf=SimpleNamespace(with_df=df, kpts=kpts),
                             max_memory=4000, stdout=sys.stdout, verbose=0)
        sign = np.array([1, 1, 1, -1, -1])
        kconserv = kpts_helper.get_kconserv(cell, kpts)
        eris = np.asarray([
            np.einsum("Lpq,Lrs,L->pqrs", factors[a, b],
                      factors[c, kconserv[a, b, c]], sign)
            for a, b, c in np.ndindex(3, 3, 3)]).reshape((3,) * 3 + (nao,) * 4)
        return mc, eris, kconserv

    def test_fragment_integrals_negative_factors(self):
        mc, eris, _ = self._negative_model(2)
        mo = np.asarray([np.eye(2)] * 3, dtype=complex)
        ref = eris.sum(axis=(0, 1, 2)) / 27
        np.testing.assert_allclose(build_fragment_eris(mc, mo), ref, atol=1e-12)

    def test_fixed_ci_energy(self):
        rng = np.random.default_rng(3)
        mo = random_mos(kmf)
        # The first case is (1a,1b) in 2 orbitals; the second has one core
        # orbital and an open-shell (1a,0b) active electron.
        for ncas, nelecas, ncore in ((2, (1, 1), 0), (1, (1, 0), 1)):
            with self.subTest(ncore=ncore):
                args = (kmf, ncas, nelecas)
                kwargs = dict(kmesh=kmesh, ncore=ncore)
                old = kLASSCF(*args, **kwargs)
                new = kLASSCF(*args, trans_sym=True, ref_cell=1, **kwargs)
                ci = random_ci(ncas, rng)
                ref = _fixed_ci_energies(old, mo, ci, old.get_h2cas(mo))[0]
                self.assertAlmostEqual(new.fixed_ci_energy(mo, ci), ref.real, 9)

    def test_exxdiv_is_rejected(self):
        las = make_las()
        with lib.temporary_env(kmf, exxdiv="ewald"):
            with self.assertRaisesRegex(NotImplementedError, "exxdiv"):
                make_las()
            with self.assertRaisesRegex(NotImplementedError, "exxdiv"):
                las.fixed_ci_energy(random_mos(kmf), random_ci(2, np.random.default_rng(1)))

    def test_reference_ci(self):
        las = make_las(ref_cell=1)
        c = np.array([[0.8, 0.0], [0.0, 0.6]], dtype=complex)
        ci = [[c * np.exp(1j * angle)] for angle in (0.3, 0.0, 1.0)]
        np.testing.assert_array_equal(las.get_ref_ci(ci), c)
        ci[2] = [np.array([[0.8, 0.0], [0.0, -0.6]], dtype=complex)]
        with self.assertRaisesRegex(ValueError, "cell 2 differs"):
            las.get_ref_ci(ci)

    def test_variables(self):
        rng = np.random.default_rng(4)
        mo = random_mos(kmf)
        for ncas, nelecas, ncore in ((2, (1, 1), 0), (1, (1, 0), 1)):
            with self.subTest(ncore=ncore):
                ci = random_ci(ncas, rng)
                args, kwargs = (kmf, ncas, nelecas), dict(kmesh=kmesh, ncore=ncore)
                old = kLASSCF(*args, **kwargs).get_ugg(mo_coeff=mo, ci=ci)
                new = kLASSCF(*args, trans_sym=True, ref_cell=1, **kwargs).get_ugg(
                    mo_coeff=mo, ci=ci)
                self.assertEqual(new.nvar_orb, old.nvar_orb)
                self.assertEqual(3 * new.nvar_ci, old.nvar_ci)

                x = rng.standard_normal((2, 2, 3, 2, 2))
                k1, k2 = x[:, 0] + 1j * x[:, 1]
                k1, k2 = (k - k.conj().transpose(0, 2, 1) for k in (k1, k2))
                np.testing.assert_allclose(
                    new.unpack_orb(new.pack_orb(k1)), old.unpack_orb(old.pack_orb(k1)),
                    atol=1e-12)

                c1, c2 = random_ci(ncas, rng), random_ci(ncas, rng)
                self.assertAlmostEqual(
                    np.vdot(new.pack(k1, c1), new.pack(k2, c2)).real,
                    np.vdot(old.pack(k1, c1), old.pack(k2, c2)).real, 11)

                y = new.pack(k1, c1)
                np.testing.assert_allclose(new.pack(*new.unpack(y)), y, atol=1e-12)
                np.testing.assert_allclose(new.unpack(y)[1][2][0], c1[2][0], atol=1e-12)

    def test_ci_gradient(self):
        rng = np.random.default_rng(5)
        mo, ci = random_mos(kmf), random_ci(2, rng)
        ref = kLASSCF(kmf, 2, (1, 1), kmesh=kmesh).get_grad_ci(mo_coeff=mo, ci=ci)
        grad = make_las(ref_cell=1).get_grad_ci(mo_coeff=mo, ci=ci)
        self.assertGreater(np.linalg.norm(ref[0][0]), 1e-2)
        for (g,), (r,) in zip(grad, ref):
            np.testing.assert_allclose(g, r, atol=1e-10)

    def test_gradient(self):
        rng = np.random.default_rng(6)
        mo = random_mos(kmf)
        for ncas, nelecas, ncore in ((2, (1, 1), 0), (1, (1, 0), 1)):
            args, kwargs = (kmf, ncas, nelecas), dict(kmesh=kmesh, ncore=ncore)
            old = kLASSCF(*args, **kwargs)
            new = kLASSCF(*args, trans_sym=True, ref_cell=1, **kwargs)
            ci = random_ci(ncas, rng)
            for hermi in (-1, 0, 1):
                with self.subTest(ncore=ncore, hermi=hermi):
                    ref = old.get_grad_orb(mo_coeff=mo, ci=ci, hermi=hermi)
                    self.assertGreater(np.linalg.norm(ref), 1e-2)
                    np.testing.assert_allclose(
                        new.get_grad_orb(mo, ci, hermi=hermi), ref, atol=1e-9)
            with self.subTest(ncore=ncore, packed=True):
                g_old = old.get_grad(mo_coeff=mo, ci=ci)
                g_new = new.get_grad(mo_coeff=mo, ci=ci)
                self.assertAlmostEqual(
                    np.linalg.norm(g_new), np.linalg.norm(g_old), 9)

    def test_summed_integrals(self):
        nmo, ncore, ncas = 4, 1, 2
        mc, eris, kconserv = self._negative_model(nmo)
        mo = np.asarray([np.eye(nmo)] * 3, dtype=complex)
        summed = SummedERIs(mc, mo, ncore, ncas)
        a = slice(ncore, ncore + ncas)
        np.testing.assert_allclose(
            summed.paaa, eris[..., :, a, a, a].sum(axis=(1, 2)) / 3, atol=1e-12)
        np.testing.assert_allclose(
            summed.paaa, build_summed_paaa(mc, mo, ncore, ncas), atol=1e-12)

        rng = np.random.default_rng(7)
        x = rng.standard_normal((2, 3, nmo, nmo))
        kappa = x[0] + 1j * x[1]  # need not be anti-Hermitian here
        ref = np.zeros((3, nmo, nmo, nmo, nmo), dtype=complex)
        for k1, k2, k3 in np.ndindex(3, 3, 3):
            eri, k4 = eris[k1, k2, k3], kconserv[k1, k2, k3]
            ref[k1] += np.einsum("xp,xbcd->pbcd", kappa[k1].conj(), eri)
            ref[k1] += np.einsum("xb,pxcd->pbcd", kappa[k2], eri)
            ref[k1] += np.einsum("xc,pbxd->pbcd", kappa[k3].conj(), eri)
            ref[k1] += np.einsum("xd,pbcx->pbcd", kappa[k4], eri)
        np.testing.assert_allclose(
            summed.paaa_derivative(kappa), ref[:, :, a, a, a] / 3, atol=1e-12)

    def test_diagonal_integrals(self):
        nmo, ncore, ncas = 4, 1, 2
        mc, eris, kconserv = self._negative_model(nmo)
        eris = eris / 3
        mo = np.asarray([np.eye(nmo)] * 3, dtype=complex)
        summed = SummedERIs(mc, mo, ncore, ncas)
        a = slice(ncore, ncore + ncas)

        ref = {name: np.zeros((3, nmo, 2, 2), dtype=complex) for name in (
            "ppaa", "ppaa_same", "papa", "papa_same", "paap", "paap_same")}
        for k, k2 in np.ndindex(3, 3):
            blocks = {
                "ppaa": np.einsum("ppcd->pcd", eris[k, k, k2][:, :, a, a]),
                "papa": np.einsum("pupv->puv", eris[k, k2, k][:, a, :, a]),
                "paap": np.einsum("puvp->puv", eris[k, k2, k2][:, a, a, :])}
            for name, block in blocks.items():
                ref[name][k] += block
                if k == k2:
                    ref[name + "_same"][k] = block
        values = summed.pair_diagonals()
        self.assertEqual(set(values), set(ref))
        for name in ref:
            np.testing.assert_allclose(values[name], ref[name], atol=1e-12, err_msg=name)

        aaaa = eris[..., a, a, a, a]
        ref = {name: np.zeros((3, 3, 2, 2, 2, 2), dtype=complex) for name in (
            "ppaa", "papa", "paap", "coulomb", "exchange")}
        for k1, k2, k3 in np.ndindex(3, 3, 3):
            ref["ppaa"][k1, k2] += aaaa[k1, k2, k3]
            ref["papa"][k1, k3] += aaaa[k1, k2, k3]
            ref["paap"][k1, kconserv[k1, k2, k3]] += aaaa[k1, k2, k3]
        for k1, k2 in np.ndindex(3, 3):
            ref["coulomb"][k1, k2] = aaaa[k1, k1, k2]
            ref["exchange"][k1, k2] = aaaa[k1, k2, k2]
        values = summed.active_blocks()
        self.assertEqual(set(values), set(ref))
        for name in ref:
            np.testing.assert_allclose(values[name], ref[name], atol=1e-12, err_msg=name)

    def test_transition_densities(self):
        rng = np.random.default_rng(8)
        mo, ci, ci1 = random_mos(kmf), random_ci(2, rng), random_ci(2, rng)
        c0, c1 = ci[0][0], ci1[0][0]
        las = make_las(ref_cell=1)
        tdm1s, tcm2 = las.make_ref_tdm1s_cm2(c0, c1)

        c1_perp, step = c1 - np.vdot(c0, c1) * c0, 1e-4

        def densities(t):
            c = c0 + t * c1_perp
            casdm1s, casdm2 = las.make_ref_casdm12([[c / np.linalg.norm(c)]] * 3)
            return casdm1s, fragment_cumulant(casdm1s, casdm2)

        for value, plus, minus in zip((tdm1s, tcm2), densities(step), densities(-step)):
            self.assertGreater(np.linalg.norm(value), 1e-2)
            np.testing.assert_allclose(value, (plus - minus) / (2 * step), atol=1e-7)

        hop = kLASSCF(kmf, 2, (1, 1), kmesh=kmesh).get_hop(mo_coeff=mo, ci=ci)
        full_tdm1s, full_tcm2 = hop.make_tdm1s2c_sub(ci1)
        expected1, expected2 = np.zeros_like(full_tdm1s[0]), np.zeros_like(full_tcm2)
        for i in range(0, 6, 2):
            s = slice(i, i + 2)
            expected1[:, s, s], expected2[s, s, s, s] = tdm1s, tcm2
        np.testing.assert_allclose(full_tdm1s[0], expected1, atol=1e-12)
        np.testing.assert_allclose(full_tcm2, expected2, atol=1e-12)

    def test_fragment_integral_response(self):
        rng = np.random.default_rng(9)
        mo, ci = random_mos(kmf), random_ci(1, rng)
        args, kwargs = (kmf, 1, (1, 0)), dict(kmesh=kmesh, ncore=1)
        old = kLASSCF(*args, **kwargs).get_hop(mo_coeff=mo, ci=ci)
        new = kLASSCF(*args, trans_sym=True, **kwargs).get_hop(mo_coeff=mo, ci=ci)
        x = rng.standard_normal(new.ugg.nvar_orb).astype(complex)
        kappa = new.ugg.unpack_orb(x)
        full = old._orbital_hamiltonian_response(kappa)[1]
        h2 = new._to_h2frag(new.eris.paaa_derivative(kappa))
        self.assertGreater(np.linalg.norm(h2), 1e-3)
        for i in range(3):
            np.testing.assert_allclose(h2[0, 0, 0, 0], full[i, i, i, i], atol=1e-10)

    def _hessian_cases(self):
        rng = np.random.default_rng(10)
        for ncas, nelecas, ncore in ((2, (1, 1), 0), (1, (1, 0), 1)):
            yield ((kmf, ncas, nelecas), dict(kmesh=kmesh, ncore=ncore),
                   random_mos(kmf), random_ci(ncas, rng), rng)

    def test_hessian(self):
        for args, kwargs, mo, ci, rng in self._hessian_cases():
            old = kLASSCF(*args, **kwargs).get_hop(mo_coeff=mo, ci=ci)
            new = kLASSCF(*args, trans_sym=True, ref_cell=1, **kwargs).get_hop(
                mo_coeff=mo, ci=ci)
            old.level_shift = new.level_shift = 0.1
            next_, norb = new.ugg.nvar_orb_external, new.ugg.nvar_orb
            for name, sector in (("ext", slice(0, next_)), ("AA", slice(next_, norb)),
                                 ("CI", slice(norb, None)), ("mixed", slice(None))):
                with self.subTest(ncore=kwargs["ncore"], sector=name):
                    x = np.zeros(new.ugg.nvar_tot, dtype=complex)
                    size = x[sector].size
                    if size == 0:
                        continue  # two active orbitals and nothing else
                    r = rng.standard_normal((2, size))
                    x[sector] = r[0] + 1j * r[1]
                    x[next_:norb] = x[next_:norb].real
                    kappa, c1 = new.ugg.unpack(x)
                    y_new = new.ugg.unpack(new._matvec(x))
                    y_old = old.ugg.unpack(old._matvec(old.ugg.pack(kappa, c1)))
                    np.testing.assert_allclose(y_new[0], y_old[0], atol=1e-9)
                    for (a,), (b,) in zip(y_new[1], y_old[1]):
                        np.testing.assert_allclose(a, b, atol=1e-9)
            np.testing.assert_allclose(
                new.get_grad(), new.las.get_grad(mo_coeff=mo, ci=ci), atol=1e-10)

    def test_hessian_finite_difference(self):
        """<x|H|x> is the second derivative of the energy of all cells."""
        step = 1e-2
        for args, kwargs, mo, ci, rng in self._hessian_cases():
            with self.subTest(ncore=kwargs["ncore"]):
                las = kLASSCF(*args, trans_sym=True, **kwargs)
                hop = las.get_hop(mo_coeff=mo, ci=ci)
                x = rng.standard_normal(hop.ugg.nvar_tot).astype(complex)
                kappa, c1 = hop.ugg.unpack(x)
                c1 = [[c - np.vdot(c0, c) * c0] for (c,), (c0,) in zip(c1, ci)]
                x = hop.ugg.pack(kappa, c1)
                x /= np.linalg.norm(x)

                def energy(t):
                    return 3 * las.fixed_ci_energy(*hop.update_mo_ci(t * x))

                e = [energy(n * step) for n in (-2, -1, 0, 1, 2)]
                gradient = (e[0] - 8 * e[1] + 8 * e[3] - e[4]) / (12 * step)
                second = (-e[0] + 16 * e[1] - 30 * e[2] + 16 * e[3] - e[4]) / (
                    12 * step**2)
                self.assertAlmostEqual(np.vdot(hop.get_grad(), x).real, gradient, 6)
                self.assertAlmostEqual(np.vdot(x, hop._matvec(x)).real, second, 5)

    def test_hessian_diagonal(self):
        for args, kwargs, mo, ci, _ in self._hessian_cases():
            with self.subTest(ncore=kwargs["ncore"]):
                old = kLASSCF(*args, **kwargs).get_hop(mo_coeff=mo, ci=ci)
                new = kLASSCF(*args, trans_sym=True, ref_cell=1, **kwargs).get_hop(
                    mo_coeff=mo, ci=ci)
                diagonal = new._get_Hdiag()
                next_, norb = new.ugg.nvar_orb_external, new.ugg.nvar_orb
                np.testing.assert_allclose(
                    diagonal[:next_], old._get_Horb_diag_external(), atol=1e-10)
                np.testing.assert_allclose(
                    diagonal[norb:], old._get_Hci_diag()[1], atol=1e-10)
                for i in range(next_, norb):
                    x = np.zeros(new.ugg.nvar_tot, dtype=complex)
                    x[i] = 1.0
                    self.assertAlmostEqual(
                        diagonal[i],
                        new._matvec(x)[i].real - new.level_shift / 2, 10)

    def test_ci_guess(self):
        mo = random_mos(kmf)
        old, new = kLASSCF(kmf, 2, (1, 1), kmesh=kmesh), make_las(ref_cell=1)
        h2 = old.get_h2cas(mo)
        for gtype in ("aufbau0", "aufbau1"):
            with self.subTest(gtype):
                ref = old.get_init_guess_ci(mo, eri_cas=h2, gtype=gtype)
                guess = new.get_init_guess_ci(mo, gtype=gtype)
                self.assertEqual(len(guess), 3)
                np.testing.assert_allclose(guess[2][0], ref[1][0], atol=1e-12)
        given = [[None], [np.diag([0.6, 0.8])], [None]]
        for (c,) in new.get_init_guess_ci(mo, ci0=given):
            np.testing.assert_array_equal(c, given[1][0])

    def test_kernel(self):
        mo = random_mos(kmf)
        for ncas, nelecas, ncore in ((2, (1, 1), 0), (1, (1, 0), 1)):
            with self.subTest(ncore=ncore):
                args, kwargs = (kmf, ncas, nelecas), dict(kmesh=kmesh, ncore=ncore)
                old = kLASSCF(*args, **kwargs)
                new = kLASSCF(*args, trans_sym=True, ref_cell=1, **kwargs)
                for las in (old, new):
                    las.conv_tol_grad = 1e-6
                    las.max_cycle_macro = 50
                    las.kernel(mo_coeff=mo)
                    self.assertTrue(las.converged)
                self.assertAlmostEqual(new.e_tot, np.real(old.e_tot), 8)
                gradient = old.get_grad(mo_coeff=new.mo_coeff, ci=new.ci)
                self.assertLess(np.linalg.norm(gradient), 2e-6)

    def test_integrals_on_disk(self):
        rng = np.random.default_rng(11)
        mo, ci = random_mos(kmf), random_ci(1, rng)
        las = kLASSCF(kmf, 1, (1, 0), kmesh=kmesh, ncore=1, trans_sym=True)
        ref = las.get_hop(mo_coeff=mo, ci=ci)
        size = ref.eris.blocks.ram_bytes
        self.assertEqual(ref.eris.blocks.disk_bytes, 0)
        x = rng.standard_normal(ref.ugg.nvar_tot).astype(complex)

        # A budget of zero, and one that holds half of the blocks.
        for budget in (0.0, size / 2):
            with self.subTest(budget=budget), patch.object(
                    mc_ao2mo_opt, "_BlockStore",
                    side_effect=lambda _: _BlockStore(budget)):
                hop = las.get_hop(mo_coeff=mo, ci=ci)
                blocks = hop.eris.blocks
                self.assertLessEqual(blocks.ram_bytes, budget)
                self.assertGreater(blocks.disk_bytes, 0)
                self.assertEqual(blocks.ram_bytes + blocks.disk_bytes, size)
                self.assertEqual(blocks.ram_bytes > 0, budget > 0)
                np.testing.assert_allclose(hop._matvec(x), ref._matvec(x), atol=1e-11)
                np.testing.assert_allclose(
                    hop._get_Hdiag(), ref._get_Hdiag(), atol=1e-11)

        las.max_memory = 0
        blocks = las.get_hop(mo_coeff=mo, ci=ci).eris.blocks
        self.assertEqual((blocks.ram_bytes, blocks.disk_bytes), (0, size))

    def test_kernel_frees_integrals(self):
        alive, counts = weakref.WeakSet(), []

        class Tracked(SummedERIs):
            def __init__(self, *args, **kwargs):
                counts.append(len(alive))
                alive.add(self)
                super().__init__(*args, **kwargs)

        las = make_las()
        las.max_cycle_macro = 3
        gc.disable()  # a reference cycle would also keep the arrays alive
        try:
            with patch.object(klasscf_transsym, "SummedERIs", Tracked):
                las.kernel(mo_coeff=random_mos(kmf))
        finally:
            gc.enable()
        self.assertGreater(len(counts), 1)
        self.assertEqual(counts, [0] * len(counts))

    def test_kernel_core_hamiltonian(self):
        las, mo = make_las(), random_mos(kmf)
        las.max_cycle_macro = 1
        with patch.object(kmf, "get_hcore", wraps=kmf.get_hcore) as get_hcore:
            las.kernel(mo_coeff=mo)
            self.assertEqual(get_hcore.call_count, 1)
        self.assertNotIn("get_hcore", las.__dict__)

        # A Hamiltonian set by the user is used, and is still there afterwards.
        shifted = np.asarray(kmf.get_hcore()) + 0.1 * np.asarray(kmf.get_ovlp())
        user = las.get_hcore = lambda *args, **kwargs: shifted
        las.kernel(mo_coeff=mo)
        self.assertIs(las.get_hcore, user)
        self.assertAlmostEqual(las.e_tot, las.fixed_ci_energy(), 9)


if __name__ == "__main__":
    unittest.main()
