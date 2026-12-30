"""k-LASSCF with translation-symmetric storage.

Every cell carries the same CI vector, so only reference-cell quantities are
needed and no (nkpts*ncas)**4 tensor should ever be formed.
"""

import numpy as np
from scipy.sparse.linalg import LinearOperator

from pyscf import lib
from pyscf.fci import cistring

from mrh.my_pyscf.pbc.mcscf.klasci import PBCLASCITransSymm
from mrh.my_pyscf.pbc.mcscf.klasscf import (
    KLASSCF_HessianOperator, KLASSCF_UnitaryGroupGenerators, PBCLASSCFNoSymm,
)
from mrh.my_pyscf.pbc.mcscf.mc_ao2mo_opt import (
    SummedERIs, build_fragment_eris, build_summed_paaa,
)
from mrh.my_pyscf.pbc.util.checks import _check_shape

# Author: Bhavnesh Jangid


def _not_implemented(name):
    """Block an inherited method that would build full active-space tensors."""
    def method(self, *args, **kwargs):
        raise NotImplementedError(
            f"{name} is not implemented for translation-symmetric k-LASSCF"
        )
    method.__name__ = name
    return method


def fragment_cumulant(casdm1s, casdm2):
    """Spin-summed 2-RDM cumulant of one cell; it is zero between cells."""
    casdm1 = casdm1s.sum(axis=0)
    cascm2 = casdm2 - np.multiply.outer(casdm1, casdm1)
    for dm in casdm1s:
        cascm2 += np.multiply.outer(dm, dm).transpose(0, 3, 2, 1)
    return cascm2


def fragment_potential(casdm1s, h2frag):
    """Mean field of the active electrons of one cell, (2, ncas, ncas)."""
    coulomb = np.tensordot(casdm1s.sum(axis=0), h2frag, axes=((0, 1), (2, 3)))
    exchange = np.tensordot(casdm1s, h2frag, axes=((1, 2), (2, 1)))
    return coulomb - exchange


def generalized_fock(h1s, paaa, casdm1s, cascm2, ncore, include_core=True):
    """F(k) = sum_s h_s(k) D_s + paaa(k) * cumulant / nk, in Bloch MOs.

    casdm1s and cascm2 belong to one cell, paaa comes from build_summed_paaa.
    Only the core and active columns are nonzero.
    """
    nkpts, ncas = h1s.shape[1], casdm1s.shape[1]
    core, active = slice(ncore), slice(ncore, ncore + ncas)
    fock = np.zeros(h1s.shape[1:], dtype=complex)
    if include_core:
        fock[:, :, core] = h1s[:, :, :, core].sum(axis=0)
    # casdm1s is <p^+ q>; F = h D uses the density <q^+ p>.
    fock[:, :, active] = np.einsum("skpq,srq->kpr", h1s[:, :, :, active], casdm1s)
    fock[:, :, active] += np.tensordot(
        paaa, cascm2, axes=((2, 3, 4), (1, 2, 3))) / nkpts
    return fock


class TransSymmActiveRotationMap:
    """Real coordinates of the active rotations that mix different cells.

    A k-diagonal kappa is translation symmetric, and its block inside one cell
    is the average of kappa(k) over k. That block is redundant with the CI
    vectors, so it is removed with an orthonormal real basis whose nk-1
    vectors sum to zero over k:

        kappa(k) = sum_m basis[k,m] X_m,  X_m anti-Hermitian (ncas**2 reals)

    This spans the same space as ActiveActiveRotationMap, without its
    (nk*ncas)**2 pair map and SVD. unpack is an isometry (Frobenius norm) and
    pack is both its adjoint and the projection onto this space.
    """

    def __init__(self, nkpts, ncas):
        self.nkpts, self.ncas = nkpts, ncas
        # Helmert basis: column m averages k <= m against k = m+1.
        self.basis = np.zeros((nkpts, nkpts - 1))
        for m in range(nkpts - 1):
            self.basis[:m+1, m] = 1.0
            self.basis[m+1, m] = -(m + 1.0)
            self.basis[:, m] /= np.sqrt((m + 1.0) * (m + 2.0))
        self._lower = np.tril_indices(ncas, -1)

    @property
    def nvar(self):
        """Number of independent real coordinates."""
        return (self.nkpts - 1) * self.ncas**2

    def pack(self, kappa_active):
        kappa = np.asarray(kappa_active)
        _check_shape(kappa, (self.nkpts, self.ncas, self.ncas), label="kappa_active")
        x = np.tensordot(self.basis, kappa, axes=(0, 0))
        x = (x - x.conj().transpose(0, 2, 1)) / 2.0
        a, b = self._lower
        lower = np.sqrt(2.0) * x[:, a, b]
        diagonal = np.einsum("maa->ma", x).imag
        return np.concatenate(
            (diagonal, lower.real, lower.imag), axis=1).ravel().astype(complex)

    def unpack(self, coordinates):
        coordinates = np.asarray(coordinates).reshape(-1)
        _check_shape(coordinates, (self.nvar,), label="active-active coordinates")
        if np.any(np.abs(coordinates.imag) > 1e-12):
            raise ValueError("active-active coordinates must be real")
        n, npair = self.ncas, len(self._lower[0])
        diagonal, real, imag = np.split(
            coordinates.real.reshape(self.nkpts - 1, n**2), (n, n + npair), axis=1)
        x = np.zeros((self.nkpts - 1, n, n), dtype=complex)
        a, b = self._lower
        x[:, a, b] = (real + 1j * imag) / np.sqrt(2.0)
        x[:, b, a] = (-real + 1j * imag) / np.sqrt(2.0)
        x[:, range(n), range(n)] = 1j * diagonal
        return np.tensordot(self.basis, x, axes=(1, 0))


class KLASSCFTransSymm_UnitaryGroupGenerators(KLASSCF_UnitaryGroupGenerators):
    """Orbital variables plus the CI vector of the reference cell only.

    The packed CI vector is sqrt(nk) times the reference-cell CSF vector.
    Packed vectors then have the same dot products as the full vectors with
    equal CI in all cells: pack(g) @ pack(x) sums over all cells, and no other
    factor of nk is needed in gradients or Hessian-vector products.

    pack_ci reads the reference cell from a list over cells; unpack_ci returns
    such a list, whose entries share one read-only array.
    """

    def __init__(self, klas, mo_coeff=None, ci=None, mo_phase=None):
        self.ref_cell = klas.ref_cell
        self.nfrags = klas.nfrags
        super().__init__(klas, mo_coeff=mo_coeff, ci=ci, mo_phase=mo_phase)
        # The parent routines below then work on a list with one cell.
        if self.ci is not None:
            self.ci = [self.ci[self.ref_cell]]

    def _init_orb(self, klas, mo_coeff, ci):
        nonfrozen = self._init_external_orb(klas)
        if not np.all(nonfrozen[self.ncore:self.ncore + klas.ncas]):
            raise NotImplementedError(
                "translation-symmetric k-LASSCF does not support frozen active orbitals")
        self.active_active_map = TransSymmActiveRotationMap(self.nkpts, klas.ncas)

    def _init_ci(self, klas, mo_coeff, ci):
        if self.frozen_ci:
            raise NotImplementedError(
                "translation-symmetric k-LASSCF does not support frozen CI")
        super()._init_ci(klas, mo_coeff, ci)
        self.ci_transformers = [self.ci_transformers[self.ref_cell]]

    def pack_ci(self, ci_sub):
        if len(ci_sub) != self.nfrags:
            raise ValueError("CI input must contain one entry per cell")
        return np.sqrt(self.nkpts) * super().pack_ci([ci_sub[self.ref_cell]])

    def unpack_ci(self, x_ci):
        (c,), = super().unpack_ci(np.asarray(x_ci) / np.sqrt(self.nkpts))
        c.setflags(write=False)
        return [[c] for _ in range(self.nfrags)]


class KLASSCFTransSymm_HessianOperator(KLASSCF_HessianOperator):
    """Hessian-vector products from one-cell densities and momentum sums.

    Along C(k) -> C(k) exp(t K(k)), c -> c + t c1, with K = kappa/2, the
    gradient G = F - F^+ changes by F' - F'^+, where F' is linear in

        h_s'   K^+ h_s + h_s K + veff[D']   (D' from both K and c1)
        P'     change of paaa, see SummedERIs.paaa_derivative
        T, L'  changes of the one-cell 1-RDM and cumulant from c1

    and the Hessian of the exponential parameterization also needs the
    commutator -[G, K]/2. The same formula holds for core, active and virtual
    rotations, so the active-active block needs no (nk*ncas)**4 matrices. The
    CI part is 2[(H - E) c1 + H' c0] projected against c0, where H' is the
    change of the one-cell Hamiltonian. Each product needs one JK build.
    """

    def __init__(self, klas, ugg, mo_coeff=None, ci=None, veff_kpts=None,
                 eris=None, **kwargs):
        # The optimizer also passes casdm1frs, h2eff and dm1s_kpts for the
        # parent class. They follow from mo_coeff and ci, and are not needed.
        unknown = set(kwargs) - {"casdm1frs", "h2eff", "dm1s_kpts"}
        if unknown:
            raise TypeError(f"unexpected arguments {sorted(unknown)}")
        self._reset_response_caches()
        self.las, self.ugg = klas, ugg
        self.mo_coeff = np.asarray(
            klas.mo_coeff if mo_coeff is None else mo_coeff, dtype=complex)
        LinearOperator.__init__(
            self, dtype=np.dtype(complex), shape=(ugg.nvar_tot, ugg.nvar_tot))
        self.ci = klas.ci if ci is None else ci
        self.level_shift = klas.ah_level_shift
        self.ncore, self.ncas = klas.ncore, klas.ncas
        self.nocc = self.ncore + self.ncas
        self.nkpts, self.nao, self.nmo = self.mo_coeff.shape
        self.active = slice(self.ncore, self.nocc)
        self.ci_transformers = ugg.ci_transformers
        self.frozen_ci = set()

        self.c0 = klas.get_ref_ci(self.ci)
        self.casdm1s, self.casdm2 = klas.make_ref_casdm12([[self.c0]] * klas.nfrags)
        self.cascm2 = fragment_cumulant(self.casdm1s, self.casdm2)
        dm1s = np.zeros((2, self.nmo, self.nmo), dtype=complex)
        dm1s[:, range(self.ncore), range(self.ncore)] = 1.0
        dm1s[:, self.active, self.active] = self.casdm1s.transpose(0, 2, 1)
        self.dm1s = np.broadcast_to(dm1s[:, None], (2, self.nkpts) + dm1s.shape[1:])
        if veff_kpts is None:
            veff_kpts = klas.get_veff(klas.cell, dm_kpts=klas.make_dm1s_kpts(
                self.mo_coeff, self.casdm1s))
        self.hcore = self._to_mo(np.asarray(klas.get_hcore()))
        self.h1s = self.hcore + self._to_mo(veff_kpts)
        self.eris = SummedERIs(
            klas, self.mo_coeff, self.ncore, self.ncas) if eris is None else eris
        self.fock1 = generalized_fock(
            self.h1s, self.eris.paaa, self.casdm1s, self.cascm2, self.ncore)
        self.gorb = self.fock1 - self.fock1.conj().transpose(0, 2, 1)

        self.h2frag = self._to_h2frag(self.eris.paaa)
        self.h1frag = klas.get_h1frag(
            self.mo_coeff, self.casdm1s, veff_kpts, self.h2frag)
        hc = klas.contract_h_frag(self.h1frag, self.h2frag, self.c0)
        energy = np.vdot(self.c0, hc).real
        self.e0 = [[energy]]  # one cell, one root, as in the parent class
        self.hci0 = hc - energy * self.c0

    def _to_mo(self, matrix_ao):
        return self.mo_coeff.conj().transpose(0, 2, 1) @ matrix_ao @ self.mo_coeff

    # Diagonal, used as the preconditioner. The parent class assembles it.

    def _get_external_diagonal_integrals(self, casdm1_kpts, dtype):
        """As in the parent class, from momentum-summed integrals.

        The 2-RDM blocks are mean-field products, which are nonzero only for
        equal pairs of momenta, plus the constant cumulant / nk.
        """
        eri = self.eris.pair_diagonals()
        dm1s, cm2 = self.casdm1s, self.cascm2 / self.nkpts
        dm1 = dm1s.sum(axis=0)

        occ = slice(self.nocc)
        pair = np.einsum("kpuv,kuv->kpu", 4.0 * eri["paap_same"][:, occ]
                         - 2.0 * eri["ppaa_same"][:, occ], casdm1_kpts)
        jkcaa = pair.real + 2.0 * np.einsum(
            "kpuv,kuv->kpv", eri["papa_same"][:, occ], casdm1_kpts)

        def contract(name, dm2):
            return np.einsum("kpwx,wxu->kpu", eri[name], dm2)

        # papa * D2[u,w,u,x]
        hdm2 = contract("papa", np.einsum("uwux->wxu", cm2))
        hdm2 += contract("papa_same", np.einsum("uw,ux->wxu", dm1, dm1)
                         - np.einsum("sux,suw->wxu", dm1s, dm1s))
        # ppaa * D2[w,x,u,u]
        half = contract("ppaa", np.einsum("wxuu->wxu", cm2)
                        + np.einsum("wx,uu->wxu", dm1, dm1))
        half -= contract("ppaa_same", np.einsum("swu,sux->wxu", dm1s, dm1s))
        # paap * D2[u,w,x,u]
        half += contract("paap", np.einsum("uwxu->wxu", cm2)
                         - np.einsum("suu,sxw->wxu", dm1s, dm1s))
        half += contract("paap_same", np.einsum("uw,xu->wxu", dm1, dm1))
        hdm2 += half.conj()

        mo_core = self.mo_coeff[:, :, :self.ncore]
        dm_core = mo_core @ mo_core.conj().transpose(0, 2, 1)
        vhf_c = self._to_mo(self.las.get_veff(
            self.las.cell, dm_kpts=np.stack((dm_core, dm_core)))).mean(axis=0)
        return vhf_c, self.eris.j_pc, self.eris.k_pc, jkcaa, hdm2

    def _get_Horb_diag_active_active(self):
        """Exact diagonal for the active-active coordinates.

        For the unit generator e(k) = B[k,m] Y_j the commutator term vanishes
        and the diagonal is Re tr(e^+ F'(e)). F' depends on e(k) and e(k')
        only through the two-momentum integrals of SummedERIs.active_blocks.
        """
        rotation, n, active = self.ugg.active_active_map, self.ncas, self.active
        basis = rotation.basis
        # Y_j from the first Helmert vector, which has weight 1/sqrt(2) at k=0.
        unit = np.eye(rotation.nvar)[:n**2] if self.nkpts > 1 else np.zeros((0, 0))
        if not len(unit):
            return np.zeros(0)
        gen = np.asarray([rotation.unpack(x)[0] for x in unit]) / basis[0, 0]
        dm1s = self.casdm1s.transpose(0, 2, 1)
        eri = self.eris.active_blocks()

        # Terms with one momentum: [h, e] D and the rotation of index p.
        h1s = self.h1s[:, :, active, active]
        local = np.zeros((len(gen), self.nkpts), dtype=complex)
        for h, dm in zip(h1s, dm1s):
            # tr(e^+ (h e - e h) D)
            local += np.einsum("jqp,kqr,jrs,sp->jk", gen.conj(), h, gen, dm,
                               optimize=True)
            local -= np.einsum("jqp,jqr,krs,sp->jk", gen.conj(), gen, h, dm,
                               optimize=True)
        fock_cm2 = np.einsum("kpbcd,qbcd->kpq", self.eris.paaa[:, active],
                             self.cascm2, optimize=True) / self.nkpts
        local += np.einsum("jpq,jxp,kxq->jk", gen.conj(), gen.conj(), fock_cm2,
                           optimize=True)

        # Terms with two momenta: cumulant, then the mean-field response.
        cm2 = self.cascm2 / self.nkpts
        pair = np.zeros((len(gen), self.nkpts, self.nkpts), dtype=complex)
        for name, spec, right in (("ppaa", "KLpxcd,qbcd->KLpqxb", gen),
                                  ("papa", "KLpbxd,qbcd->KLpqxc", gen.conj()),
                                  ("paap", "KLpbcx,qbcd->KLpqxd", gen)):
            kernel = np.einsum(spec, eri[name], cm2, optimize=True)
            pair += np.einsum("jpq,KLpqxb,jxb->jKL", gen.conj(), kernel, right,
                              optimize=True)
        change = np.einsum("jpr,srq->sjpq", gen, dm1s)
        change -= np.einsum("spr,jrq->sjpq", dm1s, gen)
        total = change.sum(axis=0)
        pair += 0.5 * np.einsum("jqp,KLpqrt,jtr->jKL", total, eri["coulomb"], total,
                                optimize=True)
        pair -= 0.5 * np.einsum("sjqp,KLptrq,sjtr->jKL", change, eri["exchange"],
                                change, optimize=True)

        diagonal = np.einsum("km,jk->mj", basis**2, local.real, optimize=True)
        diagonal += np.einsum("Km,Lm,jKL->mj", basis, basis, pair.real, optimize=True)
        return diagonal.ravel()

    def _get_Horb_diag(self):
        return np.concatenate((self._get_Horb_diag_external(),
                               self._get_Horb_diag_active_active()))

    def _get_Hci_diag(self):
        """CSF diagonal of the one-cell Hamiltonian."""
        box = self.las.fciboxes[self.las.ref_cell]
        hdiag, = box.states_make_hdiag_csf(
            self.h1frag[None], self.h2frag, self.ncas,
            self.las.nelecas_sub[self.las.ref_cell])
        (transformer,), = self.ci_transformers
        return [np.asarray(transformer.pack_csf(np.asarray(hdiag))).reshape(-1)]

    def update_mo_ci_eri(self, x, h2eff_sub=None):
        """Apply a step and rebuild the one-cell integrals."""
        mo1, ci1 = self.update_mo_ci(x)
        return mo1, ci1, self.las.get_h2frag(mo1)

    def _to_h2frag(self, paaa):
        # Completing the momentum sum gives the one-cell integrals.
        return paaa[:, self.active].sum(axis=0) / self.nkpts**2

    def get_grad(self):
        """Packed gradient, as from klas.get_grad."""
        gci = [[2.0 * self.hci0]] * self.las.nfrags
        return self.ugg.pack_gradient(self.gorb, gci)

    def _response_dm1s(self, kappa, tdm1s):
        """First-order density in Bloch MOs, (2, nkpts, nmo, nmo)."""
        response = kappa[None] @ self.dm1s - self.dm1s @ kappa[None]
        response[:, :, self.active, self.active] += tdm1s.transpose(0, 2, 1)[:, None]
        return response

    def _matvec(self, x):
        kappa, ci1 = self.ugg.unpack(x)
        kappa = kappa / 2.0
        c0, c1 = self.c0, ci1[self.las.ref_cell][0]
        paaa, h1s = self.eris.paaa, self.h1s
        tdm1s, tcm2 = self.las.make_ref_tdm1s_cm2(c0, c1)

        dm1s_ao = (self.mo_coeff @ self._response_dm1s(kappa, tdm1s)
                   @ self.mo_coeff.conj().transpose(0, 2, 1))
        veff_prime = self._to_mo(self.las.get_veff(
            self.las.cell, dm_kpts=dm1s_ao, hermi=1))
        h1s_prime = veff_prime + h1s @ kappa - kappa @ h1s
        if np.any(kappa):
            paaa_prime = self.eris.paaa_derivative(kappa)
        else:
            paaa_prime = np.zeros_like(paaa)

        fock_prime = generalized_fock(
            h1s_prime, paaa_prime, self.casdm1s, self.cascm2, self.ncore)
        fock_prime += generalized_fock(
            h1s, paaa, tdm1s, tcm2, self.ncore, include_core=False)
        gorb = fock_prime - fock_prime.conj().transpose(0, 2, 1)
        gorb -= (self.gorb @ kappa - kappa @ self.gorb) / 2.0
        gorb += self.level_shift * kappa

        # The cell's own active electrons are not part of its mean field.
        h2_prime = self._to_h2frag(paaa_prime)
        h1_prime = h1s_prime[:, :, self.active, self.active].mean(axis=1)
        h1_prime = (h1_prime - fragment_potential(tdm1s, self.h2frag)
                    - fragment_potential(self.casdm1s, h2_prime))
        hc = self.las.contract_h_frag(h1_prime, h2_prime, c0)
        gci = hc - np.vdot(c0, hc) * c0
        gci += self.las.contract_h_frag(self.h1frag, self.h2frag, c1) - self.e0[0][0] * c1
        gci -= np.vdot(self.hci0, c1) * c0 + np.vdot(c0, c1) * self.hci0
        gci = 2.0 * gci + self.level_shift * c1
        return self.ugg.pack(gorb, [[gci]] * self.las.nfrags)

    _rmatvec = _matvec


# Inherited versions of these need full active-space tensors.
for _name in ("make_tdm1s2c_sub", "get_h1eff_response", "_get_Horb_active_active",
              "_get_Horb_diag_matvec"):
    setattr(KLASSCFTransSymm_HessianOperator, _name, _not_implemented(_name))
del _name


class PBCLASSCFTransSymm(PBCLASSCFNoSymm):
    """Periodic LASSCF object with one CI vector shared by all cells.

    Restricted to one root and one LAS fragment per cell. States that break
    translation symmetry need a larger cell or PBCLASSCFNoSymm.
    """

    trans_sym = True
    ref_cell = 0
    _ugg = KLASSCFTransSymm_UnitaryGroupGenerators
    _hop = KLASSCFTransSymm_HessianOperator

    set_ref_cell = PBCLASCITransSymm.set_ref_cell
    _sanity_check_active_space_consistency = (
        PBCLASCITransSymm._sanity_check_active_space_consistency)

    def __init__(self, *args, ref_cell=0, **kwargs):
        super().__init__(*args, **kwargs)
        self.set_ref_cell(ref_cell)
        self.check_trans_symm()

    def _check_exxdiv(self):
        if self._scf.exxdiv is not None:
            raise NotImplementedError(
                "translation-symmetric k-LASSCF does not support exxdiv="
                f"{self._scf.exxdiv!r}; set kmf.exxdiv = None before the SCF")

    def get_veff(self, *args, **kwargs):
        # Every energy and derivative passes here, so later changes are caught.
        self._check_exxdiv()
        return super().get_veff(*args, **kwargs)

    def check_trans_symm(self, mo_coeff=None):
        """Raise unless there is one root and all cells are equivalent."""
        self._check_exxdiv()
        if mo_coeff is None:
            mo_coeff = self._scf.mo_coeff
        roots = [len(box.fcisolvers) for box in self.fciboxes]
        if self.nroots != 1 or len(self.weights) != 1 or set(roots) != {1}:
            raise NotImplementedError(
                "translation-symmetric k-LASSCF supports one root")
        if getattr(self, "charge", 0):
            raise ValueError(
                "translation-symmetric k-LASSCF does not support a charged cell")
        self._sanity_check_active_space_consistency(np.asarray(mo_coeff))
        smults = {box.fcisolvers[0].smult for box in self.fciboxes}
        if len(smults) != 1:
            raise ValueError(
                f"all cells must have the same spin multiplicity; got {sorted(smults)}")
        return self

    def get_h2frag(self, mo_coeff=None):
        """Two-electron integrals of one cell in the Wannier basis, (ncas,)*4."""
        if mo_coeff is None:
            mo_coeff = self.mo_coeff
        active = slice(self.ncore, self.ncore + self.ncas)
        return build_fragment_eris(self, np.asarray(mo_coeff)[:, :, active])

    def get_ref_ci(self, ci=None):
        """Reference-cell CI vector, after checking that all cells share it.

        A different overall phase per cell is allowed.
        """
        if ci is None:
            ci = self.ci
        if len(ci) != self.nfrags or any(len(roots) != 1 for roots in ci):
            raise ValueError("CI input must contain one root for every cell")
        ref = np.asarray(ci[self.ref_cell][0])
        for cell, (c,) in enumerate(ci):
            overlap = np.vdot(ref, c)
            phase = overlap / abs(overlap) if abs(overlap) else 1.0
            error = np.linalg.norm(c - phase * ref)
            if not error < 1e-8 * np.linalg.norm(ref):
                raise ValueError(
                    f"CI vector of cell {cell} differs from cell "
                    f"{self.ref_cell} (error {error:.1e})")
        return ref

    def make_ref_casdm12(self, ci=None):
        """Spin-separated 1-RDM and spin-summed 2-RDM of the reference cell."""
        ref = [[self.get_ref_ci(ci)]]
        casdm1s = self.states_make_casdm1s_sub(ci=ref)[0][0]
        casdm2 = self.states_make_casdm2_sub(ci=ref)[0][0]
        return casdm1s, casdm2

    def make_dm1s_kpts(self, mo_coeff, casdm1s, include_core=True):
        """Spin-separated AO density at each k-point, (2, nkpts, nao, nao)."""
        mo_core = mo_coeff[:, :, :self.ncore]
        mo_cas = mo_coeff[:, :, self.ncore:self.ncore + self.ncas]
        # casdm1s is <p^+ q>; the AO density needs its transpose.
        dm = np.einsum("kup,sqp,kvq->skuv", mo_cas, casdm1s, mo_cas.conj(),
                       optimize=True)
        if include_core:
            dm += mo_core @ mo_core.conj().transpose(0, 2, 1)
        return dm

    def get_h1frag(self, mo_coeff, casdm1s, veff_kpts, h2frag):
        """Spin-separated one-electron Hamiltonian seen by one cell.

        This is the k-averaged active block of hcore + veff without the mean
        field of the cell's own active electrons, shape (2, ncas, ncas).
        """
        mo_cas = mo_coeff[:, :, self.ncore:self.ncore + self.ncas]
        h1 = np.einsum("kup,skuv,kvq->spq", mo_cas.conj(),
                       self.get_hcore() + veff_kpts, mo_cas,
                       optimize=True) / self.nkpts
        return h1 - fragment_potential(casdm1s, h2frag)

    def contract_h_frag(self, h1frag, h2frag, c):
        """Apply a one-cell Hamiltonian to a determinant CI vector."""
        box = self.fciboxes[self.ref_cell]
        norb, nelec = self.ncas, self.nelecas_sub[self.ref_cell]
        absorbed = box.states_absorb_h1e(h1frag[None], h2frag, norb, nelec, 0.5)
        return box.states_contract_2e(
            absorbed, [c], norb, nelec,
            link_index=box.states_gen_linkstr(norb, nelec, False))[0]

    def make_ref_tdm1s_cm2(self, c0, c1):
        """First-order change of the one-cell 1-RDM and cumulant for c0 + c1.

        Any component of c1 along c0 is removed. Returns arrays with the
        conventions of make_ref_casdm12 and fragment_cumulant.
        """
        c1 = c1 - np.vdot(c0, c1) * c0
        box = self.fciboxes[self.ref_cell]
        solver = box.fcisolvers[0]
        norb = self.ncas
        nelec = box._get_nelec(solver, self.nelecas_sub[self.ref_cell])
        link = box.states_gen_linkstr(norb, self.nelecas_sub[self.ref_cell], False)
        tdm1s, tdm2s = solver.trans_rdm12s(
            c1, c0, norb, nelec, link_index=link[0])
        # As for casdm1s, the transpose gives <p^+ q>.
        tdm1s = np.asarray(tdm1s).swapaxes(-1, -2)
        tdm1s = tdm1s + tdm1s.conj().swapaxes(-1, -2)
        tdm2 = sum(np.asarray(block) for block in tdm2s) / 2.0
        tdm2 = tdm2 + tdm2.conj().transpose(1, 0, 3, 2)
        tdm2 = tdm2 + tdm2.transpose(2, 3, 0, 1)

        casdm1s = self.states_make_casdm1s_sub(ci=[[c0]])[0][0]
        product = np.multiply.outer(casdm1s.sum(axis=0), tdm1s.sum(axis=0))
        tcm2 = tdm2 - product - product.transpose(2, 3, 0, 1)
        for dm, tdm in zip(casdm1s, tdm1s):
            product = np.multiply.outer(dm, tdm).transpose(0, 3, 2, 1)
            tcm2 += product + product.transpose(2, 3, 0, 1)
        return tdm1s, tcm2

    def get_grad_ci(self, mo_coeff=None, ci=None, veff_kpts=None, h2frag=None):
        """CI gradient 2(H - E)c in determinants, as a list over cells.

        All entries share one read-only array. veff_kpts is the potential of
        the total density, shape (2, nkpts, nao, nao).
        """
        if mo_coeff is None:
            mo_coeff = self.mo_coeff
        mo_coeff = np.asarray(mo_coeff)
        c = self.get_ref_ci(ci)
        casdm1s = self.states_make_casdm1s_sub(ci=[[c]])[0][0]
        if veff_kpts is None:
            veff_kpts = self.get_veff(
                self.cell, dm_kpts=self.make_dm1s_kpts(mo_coeff, casdm1s))
        if h2frag is None:
            h2frag = self.get_h2frag(mo_coeff)
        h1frag = self.get_h1frag(mo_coeff, casdm1s, veff_kpts, h2frag)
        hc = self.contract_h_frag(h1frag, h2frag, c)
        gradient = 2.0 * (hc - np.vdot(c, hc) * c)
        gradient.setflags(write=False)
        return [[gradient] for _ in range(self.nfrags)]

    def get_grad_orb(self, mo_coeff=None, ci=None, veff_kpts=None, paaa=None,
                     hermi=-1):
        """Orbital gradient (hermi=-1), F (0) or its Hermitian part (1).

        F(k) = sum_s h_s(k) D_s + sum_(k2,k3) (pa|aa) * cumulant / nk

        h_s is hcore + veff of the total density. The cumulant is the same for
        all momenta, so the integrals are needed only summed over k2 and k3
        (paaa, from build_summed_paaa). As in the parent class the result is
        not divided by the number of k-points.
        """
        if hermi not in (-1, 0, 1):
            raise ValueError("kwarg 'hermi' must be -1, 0, or +1")
        if mo_coeff is None:
            mo_coeff = self.mo_coeff
        mo_coeff = np.asarray(mo_coeff)
        casdm1s, casdm2 = self.make_ref_casdm12(ci)
        if veff_kpts is None:
            veff_kpts = self.get_veff(
                self.cell, dm_kpts=self.make_dm1s_kpts(mo_coeff, casdm1s))
        if paaa is None:
            paaa = build_summed_paaa(self, mo_coeff, self.ncore, self.ncas)

        mo_h = mo_coeff.conj().transpose(0, 2, 1)
        h1s = mo_h @ (self.get_hcore() + veff_kpts) @ mo_coeff
        fock = generalized_fock(
            h1s, paaa, casdm1s, fragment_cumulant(casdm1s, casdm2), self.ncore)

        fock_h = fock.conj().transpose(0, 2, 1)
        if hermi == -1:
            return fock - fock_h
        return fock if hermi == 0 else 0.5 * (fock + fock_h)

    def get_grad(self, mo_coeff=None, ci=None, ugg=None, veff_kpts=None,
                 paaa=None, h2frag=None):
        """Packed gradient of the energy of all cells, orbitals before CI."""
        if mo_coeff is None:
            mo_coeff = self.mo_coeff
        mo_coeff = np.asarray(mo_coeff)
        if ci is None:
            ci = self.ci
        if ugg is None:
            ugg = self.get_ugg(mo_coeff=mo_coeff, ci=ci)
        if veff_kpts is None:
            casdm1s = self.states_make_casdm1s_sub(ci=[[self.get_ref_ci(ci)]])[0][0]
            veff_kpts = self.get_veff(
                self.cell, dm_kpts=self.make_dm1s_kpts(mo_coeff, casdm1s))
        if paaa is None:
            paaa = build_summed_paaa(self, mo_coeff, self.ncore, self.ncas)
        if h2frag is None:
            # Completing the sum over momenta gives the one-cell integrals.
            active = slice(self.ncore, self.ncore + self.ncas)
            h2frag = paaa[:, active].sum(axis=0) / self.nkpts**2
        gorb = self.get_grad_orb(mo_coeff, ci, veff_kpts=veff_kpts, paaa=paaa)
        gci = self.get_grad_ci(mo_coeff, ci, veff_kpts=veff_kpts, h2frag=h2frag)
        return ugg.pack_gradient(gorb, gci)

    def get_init_guess_ci(self, mo_coeff=None, h2eff_sub=None, ci0=None,
                          eri_cas=None, gtype=None):
        """One guess vector for all cells, of the type in init_guess_ci.

        A reference-cell vector in ci0 is kept. eri_cas is h2frag.
        """
        cell = self.ref_cell
        if ci0 is not None and ci0[cell] is not None and ci0[cell][0] is not None:
            return self._share_ci(ci0[cell][0])
        mo_coeff = np.asarray(self.mo_coeff if mo_coeff is None else mo_coeff)
        gtype = (self.init_guess_ci if gtype is None else gtype).lower()
        box, norb = self.fciboxes[cell], self.ncas
        solver = box.fcisolvers[0]
        nelec = box._get_nelec(solver, self.nelecas_sub[cell])
        shape = [cistring.num_strings(norb, n) for n in nelec]
        if "aufbau" in gtype:
            c = np.asarray(box.get_aufbau_guess(norb, self.nelecas_sub[cell])[0])
            c = c.reshape(shape)
            if "aufbau1" not in gtype:
                return self._share_ci(c)
            casdm1s = self.states_make_casdm1s_sub(ci=[[c]])[0][0]
        elif "vac" in gtype:
            casdm1s = np.zeros((2, norb, norb))
        else:
            raise NotImplementedError(f"CI init guess of type {gtype}")
        h2frag = self.get_h2frag(mo_coeff) if eri_cas is None else eri_cas
        veff = self.get_veff(self.cell, dm_kpts=self.make_dm1s_kpts(mo_coeff, casdm1s))
        h1frag = self.get_h1frag(mo_coeff, casdm1s, veff, h2frag)
        hdiag = solver.make_hdiag_csf(h1frag, h2frag, norb, nelec)
        guess = solver.get_init_guess(norb, nelec, solver.nroots, hdiag)
        return self._share_ci(np.asarray(guess).reshape(shape))

    def _share_ci(self, c):
        """List over cells in which every cell has its own copy of c."""
        return [[np.array(c)] for _ in range(self.nfrags)]

    def kernel(self, *args, **kwargs):
        """Run k-LASSCF, computing the core Hamiltonian only once.

        It does not depend on the orbitals, but building it for every trial
        energy costs more time and memory than the rest of the energy.
        """
        original, missing = self.get_hcore, object()
        saved = self.__dict__.get("get_hcore", missing)
        hcore = np.asarray(original())

        def get_hcore(*args, **kwargs):
            return original(*args, **kwargs) if args or kwargs else hcore

        self.get_hcore = get_hcore
        try:
            return super().kernel(*args, **kwargs)
        finally:
            if saved is missing:
                del self.get_hcore
            else:
                self.get_hcore = saved

    # Hooks called by klasscf.kernel; "h2eff" there is h2frag here.

    def _get_optimizer_eris(self, mo_coeff):
        return self.get_h2frag(mo_coeff)

    def _make_keyframe_densities(self, mo_coeff, ci):
        casdm1s = self.states_make_casdm1s_sub(ci=[[self.get_ref_ci(ci)]])[0][0]
        dm1s_kpts = self.make_dm1s_kpts(mo_coeff, casdm1s)
        veff_kpts = self.get_veff(self.cell, dm_kpts=dm1s_kpts)
        return ([casdm1s[None]] * self.nfrags, [casdm1s] * self.nfrags,
                dm1s_kpts, veff_kpts)

    def _ci_cycle(self, mo_coeff, ci0, veff_kpts, h2frag, casdm1frs, log):
        """Solve the CI problem of the reference cell and share the result."""
        cell = self.ref_cell
        h1frag = self.get_h1frag(mo_coeff, casdm1frs[cell][0], veff_kpts, h2frag)
        energy, (c,) = self.fciboxes[cell].kernel(
            h1frag[None], h2frag, self.ncas, self.nelecas_sub[cell],
            ci0=[self.get_ref_ci(ci0)], verbose=log,
            max_memory=max(400, self.max_memory - lib.current_memory()[0]))
        return [energy] * self.nfrags, self._share_ci(c)

    def _fixed_ci_energies(self, mo_coeff, ci, h2frag):
        """Total, root, and active energies per cell, as klasscf returns them."""
        e_tot, e_cas = self._energy_parts(np.asarray(mo_coeff), ci, h2frag)
        return (e_tot, np.array([e_tot]), np.array([e_cas]),
                [[np.zeros(1)] for _ in range(self.nfrags)])

    def fixed_ci_energy(self, mo_coeff=None, ci=None, h2frag=None):
        """Energy per cell at fixed orbitals and CI.

        E = E_core + tr(h D) + tr(v[D] D)/2 + sum(W * cumulant)/2

        D is the active density. The mean field v[D] is built in k-space and
        contains the interaction with all cells, so only the one-cell
        integrals W (h2frag) are needed.
        """
        if mo_coeff is None:
            mo_coeff = self.mo_coeff
        mo_coeff = np.asarray(mo_coeff)
        if h2frag is None:
            h2frag = self.get_h2frag(mo_coeff)
        return self._energy_parts(mo_coeff, ci, h2frag)[0]

    def _energy_parts(self, mo_coeff, ci, h2frag):
        """Total and active energy per cell."""
        casdm1s, casdm2 = self.make_ref_casdm12(ci)
        h1e_kpts, energy_core = self.h1e_kpts_for_cas(mo_coeff=mo_coeff)
        energy = np.einsum("kpq,pq->", h1e_kpts, casdm1s.sum(axis=0))

        dm = self.make_dm1s_kpts(mo_coeff, casdm1s, include_core=False)
        veff = self.get_veff(self.cell, dm_kpts=dm)
        energy += 0.5 * np.einsum("skuv,skvu->", veff, dm)
        energy /= self.nkpts
        energy += 0.5 * np.vdot(h2frag.conj(), fragment_cumulant(casdm1s, casdm2))
        return float((energy + energy_core / self.nkpts).real), float(energy.real)

    def state_average_(self, *args, **kwargs):
        raise NotImplementedError(
            "translation-symmetric k-LASSCF supports one root")

    state_average = state_average_


# Inherited versions of these build or require full active-space tensors.
# Replace them one at a time; do not fall back to the parent class.
for _name in (
        # Integrals and Hamiltonians
        "get_h2cas", "h2e_for_cas", "get_h2eff", "ao2mo", "_get_h2eff_df",
        "get_h2eff_slice", "h1e_for_las", "get_h1las", "get_h1eff",
        # Energies
        "energy_elec", "states_energy_elec",
        # Density matrices of the complete active space
        "states_make_casdm2", "state_make_casdm2", "make_casdm2",
        "make_casdm2s", "make_casdm3", "make_casdm3s",
        # State interaction
        "lassi"):
    setattr(PBCLASSCFTransSymm, _name, _not_implemented(_name))
del _name
