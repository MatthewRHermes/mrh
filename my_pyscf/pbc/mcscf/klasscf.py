#!/usr/bin/env python
import numpy as np
from scipy import linalg
from scipy.sparse import linalg as sparse_linalg

from pyscf import lib
from pyscf.pbc.lib import kpts_helper

from mrh.my_pyscf.mcscf.lasscf_sync_o0 import (
    LASSCF_HessianOperator as molLASSCF_HessianOperator,
)
from mrh.my_pyscf.pbc.fci import cplx_csf_helper
from mrh.my_pyscf.pbc.mcscf.klas_ao2mo import _ERIS
from mrh.my_pyscf.pbc.mcscf.klasci import (
    PBCLASCINoSymm,
    PBCLASCITransSymm,
    _cell_average_dm1s,
    _convert_h1e_mo_k_to_wann,
    kLASCI,
)
from mrh.my_pyscf.pbc.mcscf.mc1step import _get_casdm2_kpts
from mrh.my_pyscf.pbc.mcscf.productstate import (
    ImpureProductStateFCISolver,
)
from mrh.my_pyscf.pbc.mcscf.real_linear_solvers import (
    SolveScipyMINRESForCplx,
)
from mrh.my_pyscf.pbc.util.casdm2_transformation import transform_casdm2_kpts
from mrh.my_pyscf.pbc.mcscf.mc_ao2mo_opt import transform_eri_kpts_to_wannier
from mrh.my_pyscf.pbc.util.checks import _check_shape
from mrh.my_pyscf.pbc.util.wannier import get_wannier_orbs
from mrh.my_pyscf.mcscf.lasscf_sync_o0 import (
    LASSCF_UnitaryGroupGenerators as MolecularLASSCF_UnitaryGroupGenerators,
)
from mrh.my_pyscf.pbc.mcscf.active_active_rotation_map import (
    ActiveActiveRotationMap,
)

# Author: Bhavnesh Jangid

_ENERGY_COMPARISON_TOL = 1e-12  # Hartree per cell

def _response_matrix_blocks(eri, effective):
    """Contract ERI rows (leading index p) with the effective density.

    Returns the direct and conjugate response blocks, each with layout
    (p, t, x, y) for the kappa[x, y] (or conjugate) multiplying them.
    """
    # E[p,b,r,s] D[t,q,r,s] kappa[b,q].
    direct = np.einsum("pbrs,tqrs->ptbq", eri, effective, optimize=True)
    # E[p,q,r,d] D[t,q,r,s] kappa[d,s].
    direct += np.einsum("pqrd,tqrs->ptds", eri, effective, optimize=True)
    # E[p,q,c,s] D[t,q,r,s] kappa[c,r].conj().
    conjugate = np.einsum("pqcs,tqrs->ptcr", eri, effective, optimize=True)
    return np.ascontiguousarray(direct), np.ascontiguousarray(conjugate)


class KLASSCF_UnitaryGroupGenerators(MolecularLASSCF_UnitaryGroupGenerators):
    """Pack and unpack the k-LASSCF orbital and CI variables.

    Orbital variables are ordered in two sections. The ordinary nonredundant
    core-active, core-virtual, and active-virtual rotations are stored first,
    grouped by k-point. They are followed by the independent active-active
    rotations obtained from the complete real-linear active rotation map.
    All entries use complex storage, but active coefficients have real values. CI variables
    come last, ordered by fragment and root and represented in the complex CSF
    basis.
    
    Args:
        klas : object
            Periodic LAS object supplying the orbital-space dimensions,
            fragment solvers, electron counts, and optional frozen variables.

    Kwargs:
        mo_coeff : ndarray of shape (nkpts, nao, nmo), optional
            Bloch-MO coefficients. Defaults to klas.mo_coeff.
        ci : sequence, optional
            Nested [fragment][root] determinant-basis CI vectors. Defaults
            to klas.ci.
        mo_phase : ndarray of shape (nkpts, ncas, nkpts*ncas), optional
            Bloch-active to Wannier-active transformation. It defaults to
            klas.mo_phase when available and is otherwise constructed from
            the active MOs.

    Attributes:
        uniq_orb_idx : ndarray of bool
            Mask selecting ordinary nonredundant orbital rotations at every
            k-point.
        active_active_map : ActiveActiveRotationMap
            Projection defining the independent inter-fragment active-active
            rotations.
        ci_transformers : list
            CSF transformers corresponding to each fragment and CI root.
    """

    def __init__(self, klas, mo_coeff=None, ci=None, mo_phase=None):
        if mo_coeff is None:
            mo_coeff = klas.mo_coeff
        if ci is None:
            ci = getattr(klas, "ci", None)
        mo_coeff = np.asarray(mo_coeff)
        self.nkpts = len(klas.kpts)

        if mo_coeff.ndim != 3:
            msg = (
                "mo_coeff must have shape (nkpts, nao, nmo); "
                f"got {mo_coeff.shape}"
            )
            raise ValueError(msg)

        _check_shape(
            mo_coeff,
            (self.nkpts, mo_coeff.shape[1], mo_coeff.shape[2]),
            label="mo_coeff",
        )

        if ci is not None:
            if len(ci) != len(klas.fciboxes):
                raise ValueError("CI input must contain one entry per cell")
            for ifrag, (fcibox, ci_r) in enumerate(zip(klas.fciboxes, ci)):
                if ci_r is None:
                    continue
                if len(fcibox.fcisolvers) != len(ci_r):
                    msg = (
                        f"cell {ifrag} has {len(fcibox.fcisolvers)} solvers "
                        f"for {len(ci_r)} CI roots"
                    )
                    raise ValueError(msg)
        self._mo_phase_input = mo_phase
        self.ci = ci
        super().__init__(klas, mo_coeff, ci)

    def _init_external_orb(self, klas):
        """Build the masks of the k-diagonal coordinates outside active-active.

        Returns the boolean mask of orbitals that are not frozen.
        """
        self.ncore = klas.ncore
        ncore = self.ncore
        ncas = klas.ncas
        nocc = ncore + ncas
        orb_idx = np.zeros((self.nmo, self.nmo), dtype=bool)
        orb_idx[ncore:nocc, :ncore] = True
        orb_idx[nocc:, :nocc] = True
        nonfrozen = np.ones(self.nmo, dtype=bool)

        frozen = self.frozen
        if frozen is not None:
            if isinstance(frozen, (int, np.integer)):
                orb_idx[:frozen, :] = False
                orb_idx[:, :frozen] = False
                nonfrozen[:frozen] = False
            else:
                frozen = np.asarray(frozen)
                orb_idx[frozen, :] = False
                orb_idx[:, frozen] = False
                nonfrozen[frozen] = False

        self.uniq_orb_idx = np.broadcast_to(
            orb_idx, (self.nkpts, self.nmo, self.nmo),
        ).copy()
        self.nfrz_orb_idx = self.uniq_orb_idx.copy()
        return nonfrozen

    def _init_orb(self, klas, mo_coeff, ci):
        """Build the k-diagonal and projected active-active coordinates."""
        nonfrozen = self._init_external_orb(klas)
        ncore = self.ncore
        ncas = klas.ncas
        nocc = ncore + ncas
        mo_phase = self._mo_phase_input
        if mo_phase is None:
            mo_phase = getattr(klas, "mo_phase", None)
        if mo_phase is None:
            mo_act_kpts = mo_coeff[:, :, ncore:nocc]
            mo_phase = get_wannier_orbs(
                klas._scf, klas.kmesh, mo_act_kpts,
            )[-1]
        self.mo_phase = np.asarray(mo_phase)
        _check_shape(
            self.mo_phase, (self.nkpts, ncas, self.nkpts * ncas),
            label="mo_phase",
        )

        active_nonfrozen = nonfrozen[ncore:nocc]
        active_pair_mask = np.broadcast_to(
            np.tril(np.ones((ncas, ncas), dtype=bool)),
            (self.nkpts, ncas, ncas),
        ).copy()
        active_pair_mask &= active_nonfrozen[None, :, None]
        active_pair_mask &= active_nonfrozen[None, None, :]
        self.active_active_map = ActiveActiveRotationMap(
            self.mo_phase, klas.ncas_sub,
            bloch_pair_mask=active_pair_mask,
            verbose=lib.logger.new_logger(
                klas, getattr(klas, "verbose", lib.logger.QUIET),
            ),
        )

    def _det2csf(self, transformer, ci):
        return cplx_csf_helper.vec_det2csf_cplx(
            transformer, ci, normalize=False,
        )

    def _csf2det(self, transformer, ci):
        return cplx_csf_helper.vec_csf2det_cplx(
            transformer, ci, normalize=False,
        )

    def _zero_ci(self, transformer, ci_ref, dtype):
        shape = self._ci_shape(transformer, ci_ref)
        return np.zeros(shape, dtype=dtype)

    def _format_ci(self, transformer, ci, ci_ref):
        return np.asarray(ci).reshape(self._ci_shape(transformer, ci_ref))

    @staticmethod
    def _ci_shape(transformer, ci_ref):
        if ci_ref is not None:
            return np.shape(ci_ref)
        return transformer.ndeta, transformer.ndetb

    @property
    def nvar_orb_external(self):
        """int: Number of ordinary k-diagonal Bloch orbital variables."""
        return int(np.count_nonzero(self.uniq_orb_idx))

    @property
    def nvar_orb_active_active(self):
        """int: Number of projected active-active orbital variables."""
        return self.active_active_map.nvar

    @property
    def nvar_orb(self):
        """int: Total number of independent orbital variables."""
        return self.nvar_orb_external + self.nvar_orb_active_active

    # Active coordinates are real-valued; external orbital and CI entries
    # have independent real and imaginary components, all in complex storage.
    active_coordinates_real = True

    @property
    def imaginary_mask(self):
        mask = np.ones(self.nvar_tot, dtype=bool)
        mask[self.nvar_orb_external:self.nvar_orb] = False
        return mask

    @property
    def nvar_real(self):
        return self.nvar_tot + int(self.imaginary_mask.sum())

    def to_real(self, vector):
        """Compact real layout: all real parts, then enabled imaginary parts."""
        vector = np.asarray(vector).reshape(-1)
        _check_shape(vector, (self.nvar_tot,), label="combined vector")
        if not np.all(np.isfinite(vector)):
            raise ValueError("combined vector must contain only finite values")
        if np.any(np.abs(vector.imag[~self.imaginary_mask]) > 1e-12):
            raise ValueError("active-active coordinates must be real-valued")
        return np.concatenate((vector.real, vector.imag[self.imaginary_mask]))

    def from_real(self, vector):
        """Restore complex storage without adding active imaginary directions."""
        vector = np.asarray(vector)
        _check_shape(vector, (self.nvar_real,), label="real vector")
        if np.iscomplexobj(vector) or not np.all(np.isfinite(vector)):
            raise ValueError("real vector must contain finite real values")
        result = np.asarray(vector[:self.nvar_tot], dtype=complex)
        result.imag[self.imaginary_mask] = vector[self.nvar_tot:]
        return result

    def project_orb_gradient(self, matrix):
        """Adjoint of x -> unpack_orb(x)/2 in the real Euclidean metric.

        Energy derivatives are Re vdot(project_orb_gradient(G), x).
        G is the full Frobenius orbital derivative, summed over k-points.
        This method supplies the gradient normalization, not an energy/cell
        normalization; divide the directional derivative by nkpts separately.
        """
        matrix = np.asarray(matrix)
        _check_shape(matrix, (self.nkpts, self.nmo, self.nmo), label="orbital gradient")
        skew = (matrix - matrix.conj().transpose(0, 2, 1)) / 2.0
        return self.pack_orb(skew)

    def pack_gradient(self, gorb, gci):
        """Project the orbital gradient and transform CI derivatives to CSFs."""
        return np.concatenate((self.project_orb_gradient(gorb), self.pack_ci(gci)))

    def addr2idstr(self, addr):
        if self.nvar_orb_external <= addr < self.nvar_orb:
            return "orb active-active: {}".format(
                addr - self.nvar_orb_external,
            )
        return super().addr2idstr(addr)

    def pack_orb(self, kappa):
        """Pack Bloch orbital rotations into independent coordinates.

        Args:
            kappa : ndarray of shape (nkpts, nmo, nmo)
                Anti-Hermitian orbital-rotation matrices. External lower
                pairs are read; active components are projected in the real
                Frobenius metric. Active coordinates are divided by sqrt(2)
                so unpack_orb(x) has squared norm 2*Re vdot(x,x).

        Returns:
            ndarray of shape (nvar_orb,)
                Ordinary orbital variables followed by projected
                active-active variables.
        """
        kappa = np.asarray(kappa)
        _check_shape(kappa, (self.nkpts, self.nmo, self.nmo), label="kappa")
        x_external = np.asarray(kappa[self.uniq_orb_idx]).reshape(-1)
        active = slice(
            self.ncore, self.ncore + self.active_active_map.ncas,
        )
        # sqrt(2) matches the norm of one complex external lower pair.
        x_active_active = self.active_active_map.pack(
            kappa[:, active, active],
        ) / np.sqrt(2.0)
        return np.concatenate((x_external, x_active_active))

    def unpack_orb(self, x_orb):
        """Unpack independent coordinates as anti-Hermitian rotations.

        Args:
            x_orb : array-like of shape (nvar_orb,)
                Complex storage: external pairs are complex; active
                coefficients have real values. Their normalized map generators
                are multiplied by sqrt(2) to match the external-pair metric.

        Returns:
            ndarray of shape (nkpts, nmo, nmo)
                Anti-Hermitian orbital-rotation matrix for each k-point.
        """
        x_orb = np.asarray(x_orb).reshape(-1)
        if x_orb.size != self.nvar_orb:
            msg = (
                f"orbital vector has size {x_orb.size}; "
                f"expected {self.nvar_orb}"
            )
            raise ValueError(msg)
        dtype = np.result_type(
            x_orb.dtype, self.active_active_map.basis.dtype, np.complex128,
        )
        kappa = np.zeros(
            (self.nkpts, self.nmo, self.nmo), dtype=dtype,
        )
        nvar_external = self.nvar_orb_external
        kappa[self.uniq_orb_idx] = x_orb[:nvar_external]
        kappa -= kappa.conj().transpose(0, 2, 1)
        active = slice(
            self.ncore, self.ncore + self.active_active_map.ncas,
        )
        kappa[:, active, active] += np.sqrt(2.0) * self.active_active_map.unpack(
            x_orb[nvar_external:],
        )
        return kappa


def get_ugg(klas, mo_coeff=None, ci=None, mo_phase=None):
    """Construct the unitary-group generator used by k-LASSCF.

    The construction is dispatched through klas._ugg so that periodic
    LAS subclasses can replace the parameterization without overriding this
    convenience method.

    Args:
        klas : object
            Periodic LAS object for which the parameterization is built.

    Kwargs:
        mo_coeff : ndarray of shape (nkpts, nao, nmo), optional
            Bloch-MO coefficients. Defaults to klas.mo_coeff in the
            generator constructor.
        ci : sequence, optional
            Nested [fragment][root] determinant-basis CI vectors. Defaults
            to klas.ci in the generator constructor.
        mo_phase : ndarray of shape (nkpts, ncas, nkpts*ncas), optional
            Bloch-active to Wannier-active transformation. When omitted, the
            generator obtains or constructs it from klas.

    Returns:
        KLASSCF_UnitaryGroupGenerators
            Orbital/CI parameterization associated with the supplied state.
    """
    return klas._ugg(
        klas, mo_coeff=mo_coeff, ci=ci, mo_phase=mo_phase,
    )


def get_grad_ci(klas, mo_coeff=None, ci=None, ugg=None, 
                casdm1frs=None, h1eff=None, h2eff=None):
    """Evaluate the k-LASSCF energy gradient with respect to the CI vectors.

    For each fragment and root, this function constructs the local Hamiltonian
    action and removes its component parallel to the reference CI vector. The
    resulting determinant-basis residual is

    2 * (H c - <c|H|c> c).

    Constructing the residual directly keeps the gradient layer independent
    of the k-LASSCF Hessian operator.

    Args:
        klas : object
            Periodic LAS object supplying fragment solvers and active-space
            integral builders.

    Kwargs:
        mo_coeff : ndarray of shape (nkpts, nao, nmo), optional
            Bloch-MO coefficients. Defaults to klas.mo_coeff.
        ci : sequence, optional
            Nested [fragment][root] determinant-basis CI vectors. Defaults
            to klas.ci.
        ugg : KLASSCF_UnitaryGroupGenerators, optional
            Accepted for compatibility with the combined-gradient interface;
            it is not needed to form determinant-basis CI residuals.
        casdm1frs : sequence, optional
            Fragment- and root-resolved active-space one-particle density
            matrices used to build h1eff when it is not supplied.
        h1eff : sequence, optional
            Effective one-electron Hamiltonians for each fragment, with each
            array shaped (nroots, 2, ncas_frag, ncas_frag).
        h2eff : ndarray of shape (ncastot,)*4, optional
            Two-electron integrals in the complete Wannier active space.

    Returns:
        grad_ci: list of list of ndarray
            Nested [fragment][root] determinant-basis CI gradients with
            the same individual shapes as ci.

    Raises:
        ValueError
            If the supplied integral arrays are inconsistent with the active
            spaces or fragment count.
    """
    if mo_coeff is None:
        mo_coeff = klas.mo_coeff
    if ci is None:
        ci = klas.ci
    if h2eff is None:
        h2eff = klas.get_h2cas(mo_coeff)
    h2eff = np.asarray(h2eff)

    ncas_sub = np.asarray(klas.ncas_sub, dtype=int)
    ncastot = int(ncas_sub.sum())

    _check_shape(h2eff, (ncastot,) * 4, label="h2eff")

    if h1eff is None:
        if casdm1frs is None:
            casdm1frs = klas.states_make_casdm1s_sub(ci=ci, ncas_sub=ncas_sub,
                                                     nelecas_sub=klas.nelecas_sub,
                                                     )
        casdm1s_sub = klas.make_casdm1s_sub(ci=ci, casdm1frs=casdm1frs,)

        h1eff = klas.h1e_for_las(
            mo_coeff=mo_coeff, ci=ci, ncas_sub=ncas_sub,
            nelecas_sub=klas.nelecas_sub,
            casdm1s_sub=casdm1s_sub, casdm1frs=casdm1frs,
            eri_cas=h2eff,
        )

    if len(h1eff) != len(ncas_sub):
        msg = "h1eff must contain one entry for every fragment/cell"
        raise ValueError(msg)

    gradient = []
    offset = 0
    for ifrag, (fcibox, norb, nelec, h1frs, ci_r) in enumerate(zip(
            klas.fciboxes, ncas_sub, klas.nelecas_sub, h1eff, ci)):
        stop = offset + int(norb)

        _check_shape(h1frs, (klas.nroots, 2, norb, norb),
                     label=f"h1fr_{ifrag}",)

        h2frag = h2eff[offset:stop, offset:stop, offset:stop, offset:stop]
        linkstr = fcibox.states_gen_linkstr(norb, nelec, False)
        absorbed = fcibox.states_absorb_h1e(
            h1frs, h2frag, norb, nelec, 0.5,
        )

        hci_r = fcibox.states_contract_2e(
            absorbed, ci_r, norb, nelec, link_index=linkstr,
        )

        # Finally gradient:
        gradient.append([
            2.0 * (hc - np.vdot(c, hc) * c)
            for hc, c in zip(hci_r, ci_r)
        ])
        offset = stop
    return gradient


def _active_cumulant(dm2, dm1s):
    """Subtract the spin-resolved mean-field terms from the active 2-RDM."""
    dm1 = dm1s.sum(axis=0)
    result = dm2 - np.multiply.outer(dm1, dm1)
    for spin_dm in dm1s:
        result += np.multiply.outer(spin_dm, spin_dm).transpose(0, 3, 2, 1)
    return result


def get_grad_orb(klas, mo_coeff=None, ci=None, h2eff_sub=None,
                 veff_kpts=None, dm1s_kpts=None, hermi=-1):
    """Evaluate the k-LASSCF orbital gradient or effective Fock matrix.

    The one-body contribution is formed independently at each k-point. The
    active-space two-body cumulant is transformed from the Wannier basis to
    momentum-conserving Bloch components and contracted with the paaa AO2MO
    intermediates.

    Args:
        klas : object
            Periodic LAS object supplying density matrices, integrals, and
            k-point metadata.

    Kwargs:
        mo_coeff : ndarray of shape (nkpts, nao, nmo), optional
            Bloch-MO coefficients. Defaults to klas.mo_coeff.
        ci : sequence, optional
            Nested [fragment][root] Wannier-basis CI vectors. Defaults to
            klas.ci.
        h2eff_sub : _ERIS or ndarray, optional
            Object providing paaa(k1, k2, k3) or an explicit array with
            shape (nkpts, nkpts, nkpts, nmo, ncas, ncas, ncas). It is
            constructed with klas._klasscf_eris when omitted.
        veff_kpts : ndarray of shape (2, nkpts, nao, nao), optional
            Spin-resolved state-averaged effective potential in the AO basis.
        dm1s_kpts : ndarray of shape (2, nkpts, nao, nao), optional
            Spin-resolved state-averaged one-particle density matrix in the AO
            basis.
        hermi : {-1, 0, 1}, optional
            Selects the returned part of the effective Fock matrix. -1
            returns F - F†, the anti-Hermitian orbital gradient; 0
            returns F; and 1 returns (F + F†) / 2.

    Returns:
        ndarray of shape (nkpts, nmo, nmo)
            Orbital gradient or requested Hermitian component. The
            anti-Hermitian result is not divided by the number of k-points.

    Raises:
        ValueError
            If an input has an incompatible shape or hermi is not one of
            -1, 0, and 1.
    """
    cell = klas._scf.cell
    kpts = klas.kpts
    nkpts = len(kpts)

    if mo_coeff is None:
        mo_coeff = klas.mo_coeff
    mo_coeff = np.asarray(mo_coeff)
    if ci is None:
        ci = klas.ci
    if dm1s_kpts is None:
        dm1s_kpts = klas.make_rdm1s(mo_coeff=mo_coeff, ci=ci)
    if h2eff_sub is None:
        h2eff_sub = klas._klasscf_eris(klas, mo_coeff)
    if veff_kpts is None:
        veff_kpts = klas.get_veff(cell, dm_kpts=dm1s_kpts)

    _, nmo = mo_coeff.shape[-2:]
    ncore = klas.ncore
    ncas = klas.ncas
    nocc = ncore + ncas
    ncastot = nkpts * ncas

    get_paaa = getattr(h2eff_sub, "paaa", None)
    if get_paaa is None:
        _check_shape(
            h2eff_sub,
            (nkpts, nkpts, nkpts, nmo, ncas, ncas, ncas),
            label="h2eff_sub",
        )
        get_paaa = lambda k1, k2, k3: h2eff_sub[k1, k2, k3]

    dtype = np.result_type(
        mo_coeff.dtype, veff_kpts.dtype, dm1s_kpts.dtype,
    )
    ovlp_kpts = klas._scf.get_ovlp(kpts=kpts)
    hcore_kpts = klas.get_hcore(kpts=kpts)
    h1es_kpts = hcore_kpts[None, :, :, :] + veff_kpts

    f1 = np.empty((nkpts, nmo, nmo), dtype=dtype)
    for k in range(nkpts):
        smo_coeff_k = ovlp_kpts[k] @ mo_coeff[k]
        dm1s_mo = (
            smo_coeff_k.conj().T @ dm1s_kpts[:, k] @ smo_coeff_k
        )

        h1es_mo = (
            mo_coeff[k].conj().T @ h1es_kpts[:, k] @ mo_coeff[k]
        )
        f1[k] = (
            h1es_mo[0] @ dm1s_mo[0]
            + h1es_mo[1] @ dm1s_mo[1]
        )

    # Convert the spin-summed 2-RDM to its cumulant in the Wannier basis.
    # d_cum = d2 - d1 x d1 + d1a x d1a + d1b x d1b
    # Remember how the d1s are stored in pyscf.
    casdm2 = klas.make_casdm2(ci=ci)
    _check_shape(casdm2, (ncastot,) * 4, label="casdm2")
    casdm1s = klas.make_casdm1s(ci=ci)
    _check_shape(casdm1s, (2, ncastot, ncastot), label="casdm1s")
    # Subtract the mean field already included in the k-diagonal potential.
    casdm1s = _cell_average_dm1s(casdm1s, nkpts)
    casdm2 = _active_cumulant(casdm2, casdm1s)

    mo_act_kpts = mo_coeff[:, :, ncore:nocc]
    mo_phase = get_wannier_orbs(
        klas._scf, klas.kmesh, mo_act_kpts,
    )[-1]
    kconserv = kpts_helper.get_kconserv(cell, kpts)

    for k1, k2, k3 in kpts_helper.loop_kkk(nkpts):
        k4 = kconserv[k1, k2, k3]
        casdm2_kpts = _get_casdm2_kpts(
            casdm2, mo_phase, (k1, k2, k3, k4),
        )
        f1[k1][:, ncore:nocc] += np.tensordot(
            get_paaa(k1, k2, k3), casdm2_kpts,
            axes=((1, 2, 3), (1, 2, 3)),
        )

    f1_h = f1.conj().transpose(0, 2, 1)
    if hermi == -1:
        return f1 - f1_h
    if hermi == 0:
        return f1
    if hermi == 1:
        return 0.5 * (f1 + f1_h)
    raise ValueError("kwarg 'hermi' must be -1, 0, or +1")


def get_grad(klas, mo_coeff=None, ci=None, ugg=None, h2eff_sub=None,
             veff_kpts=None, dm1s_kpts=None, casdm1frs=None,
             h1eff=None, h2eff=None):
    """Return the packed k-LASSCF orbital and CI energy gradient.

    The orbital derivative is projected with the adjoint of the half-generator
    orbital update, followed by the CI derivative in CSF coordinates. The
    result differentiates the extensive supercell energy; divide directional
    contractions by nkpts for energy per primitive cell.

    Args:
        klas : object
            Periodic LAS object providing the gradient methods.

    Kwargs:
        mo_coeff : ndarray of shape (nkpts, nao, nmo), optional
            Bloch-MO coefficients. Defaults to klas.mo_coeff.
        ci : sequence, optional
            Nested [fragment][root] determinant-basis CI vectors. Defaults
            to klas.ci.
        ugg : KLASSCF_UnitaryGroupGenerators, optional
            Parameterization used to pack the result. It is constructed from
            mo_coeff and ci when omitted.
        h2eff_sub : _ERIS or ndarray, optional
            paaa intermediates forwarded to :func:`get_grad_orb`.
        veff_kpts : ndarray, optional
            Spin-resolved effective potential forwarded to
            :func:`get_grad_orb`.
        dm1s_kpts : ndarray, optional
            Spin-resolved AO density forwarded to :func:`get_grad_orb`.
        casdm1frs : sequence, optional
            Fragment/root density matrices forwarded to :func:`get_grad_ci`.
        h1eff : sequence, optional
            Fragment effective one-electron Hamiltonians forwarded to
            :func:`get_grad_ci`.
        h2eff : ndarray, optional
            Wannier active-space two-electron integrals forwarded to
            :func:`get_grad_ci`.

    Returns:
        ndarray of shape (ugg.nvar_tot,)
            Packed complex gradient with orbital variables before CI
            variables.
    """
    if mo_coeff is None:
        mo_coeff = klas.mo_coeff
    if ci is None:
        ci = klas.ci
    if ugg is None:
        ugg = klas.get_ugg(mo_coeff=mo_coeff, ci=ci)
    gorb = klas.get_grad_orb(
        mo_coeff=mo_coeff, ci=ci, h2eff_sub=h2eff_sub,
        veff_kpts=veff_kpts, dm1s_kpts=dm1s_kpts,
    )
    gci = klas.get_grad_ci(
        mo_coeff=mo_coeff, ci=ci, ugg=ugg, casdm1frs=casdm1frs,
        h1eff=h1eff, h2eff=h2eff,
    )
    pack_gradient = getattr(ugg, "pack_gradient", ugg.pack)
    return pack_gradient(gorb, gci)


class KLASSCF_HessianOperator(molLASSCF_HessianOperator):
    """Hessian operator for k-LASSCF.

    The periodic operator retains one determinant-basis CI vector per
    fragment and root internally. Its external vector layout is delegated to
    the k-LASSCF unitary-group generator.

    This initial interface provides the common vector-layout helpers. The
    response blocks and their intermediates are supplied by subsequent
    implementation layers.
    """

    def __init__(
            self, klas, ugg, mo_coeff=None, ci=None, casdm1frs=None,
            h1eff=None, h2eff=None, kpts=None, kmesh=None, casdm2fr=None,
            eris=None, veff_kpts=None, dm1s_kpts=None, mo_phase=None):
        """Initialize the periodic Hessian intermediates.

        Args:
            klas : object
                Periodic LASCI object defining the reference state.
            ugg : KLASSCF_UnitaryGroupGenerators
                Orbital/CI parameterization for external trial vectors.

        Kwargs:
            mo_coeff, ci : optional
                Reference orbitals and CI vectors. They default to the
                corresponding attributes of klas.
            casdm1frs, casdm2fr : optional
                Precomputed fragment density matrices in the Wannier basis.
            h1eff, h2eff : optional
                Precomputed local one-electron Hamiltonians and full Wannier
                active-space two-electron integrals.
            kpts, kmesh : optional
                BvK k-points and three-dimensional k-point mesh.
            eris : optional
                Lazy block-MO periodic ERI object.
            veff_kpts, dm1s_kpts : optional
                Spin-resolved AO potential and density at every k-point.
            mo_phase : optional
                Wannier-to-Bloch active-space transformation.
        """
        if mo_coeff is None:
            mo_coeff = klas.mo_coeff
        if ci is None:
            ci = klas.ci
        if kpts is None:
            kpts = klas.kpts
        if kmesh is None:
            kmesh = klas.kmesh
        kpts = np.asarray(kpts)
        kmesh = tuple(int(n) for n in kmesh)

        if len(kmesh) != 3:
            raise ValueError("kmesh must contain three positive integers")
        
        ncell = int(np.prod(kmesh))
        if len(kpts) != ncell:
            raise ValueError(f"kpts and kmesh are inconsistent: {len(kpts)} != {ncell}")

        self.las = klas
        self.ugg = ugg
        self.mo_coeff = np.asarray(mo_coeff)
        sparse_linalg.LinearOperator.__init__(self, dtype=self.mo_coeff.dtype,
                                              shape=(ugg.nvar_tot, ugg.nvar_tot))
        self.ci = ci
        self.kpts = kpts
        self.kmesh = kmesh
        self.nkpts = len(kpts)
        self.ncell = ncell

        self.level_shift = klas.ah_level_shift
        self.ncore = klas.ncore
        self.ncas_sub = np.asarray(klas.ncas_sub)
        self.nelecas_sub = np.asarray(klas.nelecas_sub)
        self.ncas = int(klas.ncas)
        self.ncastot = self.ncas * self.nkpts
        self.nao = self.mo_coeff.shape[-2]
        self.nmo = self.mo_coeff.shape[-1]
        self.nocc = self.ncore + self.ncas
        if np.sum(self.ncas_sub) != self.ncastot:
            msg = ("Wannier and block-MO active spaces are inconsistent: "
                f"sum(ncas_sub)={np.sum(self.ncas_sub)}, but ncastot="
                f"ncas*nkpts={self.ncastot}")
            raise ValueError(msg)

        self.fciboxes = klas.fciboxes
        self.nroots = klas.nroots
        self.weights = klas.weights
        self.ci_transformers = ugg.ci_transformers
        self.frozen_ci = set(getattr(ugg, "frozen_ci", None) or [])

        if len(self.ci_transformers) != len(self.ci):
            msg = "ugg.ci_transformers must contain one entry per CI cell"
            raise ValueError(msg)
        
        for ifrag, (transformers, ci0_r) in enumerate(zip(
                self.ci_transformers, self.ci)):
            if len(transformers) != len(ci0_r):

                msg = (
                    f"cell {ifrag} has {len(transformers)} CSF transformers "
                    f"for {len(ci0_r)} CI roots"
                )
                raise ValueError(msg)

        self._init_dms_(casdm1frs, casdm2fr, dm1s_kpts)
        self._init_ham_(h1eff, h2eff, veff_kpts)
        self._init_eri_(eris)
        self._init_orb_(mo_phase)
        self._init_ci_()
        self._reset_response_caches()

    def _reset_response_caches(self):
        """Drop every cache derived from the RDMs, integrals, or orbitals.

        Called at the start of each _init_dms_, _init_ham_, _init_eri_ and
        _init_orb_, so re-running any of them outside __init__ cannot leave
        a stale cache behind.
        """
        self._Horb_diag_matvec_cache = None
        self._Horb_diag_external_cache = None
        self._Horb_active_active_cache = None
        self._active_wannier_intermediates_cache = None
        self._close_active_wannier_response()
        self._Horb_external_active_cross_cache = None

    def _close_active_wannier_response(self):
        """Drop the cached AA response matrices and close their temp file."""
        self._active_wannier_response_cache = None
        handle = getattr(self, "_active_wannier_response_file", None)
        self._active_wannier_response_file = None
        if handle is not None:
            try:
                handle.close()
            except Exception:
                pass

    def __del__(self):
        self._close_active_wannier_response()

    def _init_dms_(self, casdm1frs, casdm2fr=None, dm1s_kpts=None):
        """Initialize reference density matrices in their natural bases.

        casdm1s, casdm2, and cascm2 are retained in the complete
        Wannier active space. dm1s_kpts is spin resolved in the AO basis,
        while dm1s is its block-MO representation.
        """
        self._reset_response_caches()
        if casdm1frs is None:
            casdm1frs = self.las.states_make_casdm1s_sub(
                ci=self.ci,
                ncas_sub=self.ncas_sub,
                nelecas_sub=self.nelecas_sub,
            )

        self.casdm1frs = casdm1frs
        self.casdm1fs = self.las.make_casdm1s_sub(casdm1frs=casdm1frs,)
        self.casdm1rs = self.las.states_make_casdm1s(casdm1frs=casdm1frs,)
        self.casdm1s = np.einsum(
            "r,rsij->sij", self.weights, self.casdm1rs,
            optimize=True,
        )

        if casdm2fr is None:
            casdm2fr = self.las.states_make_casdm2_sub(
                ci=self.ci,
                ncas_sub=self.ncas_sub,
                nelecas_sub=self.nelecas_sub,
            )
        self.casdm2fr = casdm2fr
        self.casdm2 = self.las.make_casdm2(
            ci=self.ci,
            ncas_sub=self.ncas_sub,
            nelecas_sub=self.nelecas_sub,
            casdm1frs=self.casdm1frs,
            casdm2fr=self.casdm2fr,
        )
        _check_shape(
            self.casdm1s, (2, self.ncastot, self.ncastot),
            label="casdm1s",
        )
        _check_shape(
            self.casdm2, (self.ncastot,) * 4, label="casdm2",
        )

        # The Wannier active-active response uses the full fragment density.
        # The Bloch response uses the density already included by k-diagonal J/K.
        self.cascm2 = _active_cumulant(self.casdm2, self.casdm1s)
        self.cascm2.setflags(write=False)
        self._bloch_casdm1s = _cell_average_dm1s(self.casdm1s, self.nkpts)

        if dm1s_kpts is None:
            dm1s_kpts = self.las.make_rdm1s(
                mo_coeff=self.mo_coeff,
                ci=self.ci,
                casdm1s_sub=self.casdm1fs,
            )
        self.dm1s_kpts = np.asarray(dm1s_kpts)
        _check_shape(
            self.dm1s_kpts, (2, self.nkpts, self.nao, self.nao),
            label="dm1s_kpts",
        )

        ovlp_kpts = np.asarray(self.las._scf.get_ovlp(kpts=self.kpts))
        _check_shape(
            ovlp_kpts, (self.nkpts, self.nao, self.nao),
            label="ovlp_kpts",
        )
        dtype = np.result_type(
            self.mo_coeff.dtype, self.dm1s_kpts.dtype, ovlp_kpts.dtype,
        )
        self.dm1s = np.empty(
            (2, self.nkpts, self.nmo, self.nmo), dtype=dtype,
        )
        for k in range(self.nkpts):
            smo_coeff = ovlp_kpts[k] @ self.mo_coeff[k]
            self.dm1s[:, k] = (
                smo_coeff.conj().T @ self.dm1s_kpts[:, k] @ smo_coeff
            )

    def _init_ham_(self, h1eff, h2eff, veff_kpts=None):
        """Initialize block-MO and Wannier-basis Hamiltonians.

        h1frs[f][r] is the spin-resolved effective one-electron
        Hamiltonian for fragment f and root r. eri_cas contains
        the two-electron integrals over the complete Wannier active space.
        hcore and h1s retain a k-point axis and use the block-MO basis.
        """
        self._reset_response_caches()
        if h2eff is None:
            h2eff = self.las.get_h2cas(self.mo_coeff)
        h2eff = np.asarray(h2eff)
        _check_shape(h2eff, (self.ncastot,) * 4, label="h2eff")

        if veff_kpts is None:
            veff_kpts = self.las.get_veff(
                self.las._scf.cell, dm_kpts=self.dm1s_kpts,
            )

        self.veff_kpts = np.asarray(veff_kpts)
        _check_shape(
            self.veff_kpts, (2, self.nkpts, self.nao, self.nao),
            label="veff_kpts",
        )

        hcore_kpts = np.asarray(self.las.get_hcore(kpts=self.kpts))
        _check_shape(
            hcore_kpts, (self.nkpts, self.nao, self.nao),
            label="hcore_kpts",
        )
        dtype = np.result_type(
            self.mo_coeff.dtype, self.veff_kpts.dtype, hcore_kpts.dtype,
        )
        self.hcore = np.empty(
            (self.nkpts, self.nmo, self.nmo), dtype=dtype,
        )
        self.h1s = np.empty(
            (2, self.nkpts, self.nmo, self.nmo), dtype=dtype,
        )
        for k in range(self.nkpts):
            mo_coeff = self.mo_coeff[k]
            mo_coeff_h = mo_coeff.conj().T
            self.hcore[k] = mo_coeff_h @ hcore_kpts[k] @ mo_coeff
            self.h1s[:, k] = (
                mo_coeff_h
                @ (hcore_kpts[k][None] + self.veff_kpts[:, k])
                @ mo_coeff
            )

        if h1eff is None:
            h1eff = self.las.h1e_for_las(
                mo_coeff=self.mo_coeff,
                ci=self.ci,
                ncas_sub=self.ncas_sub,
                nelecas_sub=self.nelecas_sub,
                casdm1s_sub=self.casdm1fs,
                casdm1frs=self.casdm1frs,
                eri_cas=h2eff,
                veff=self.veff_kpts,
            )

        if len(h1eff) != len(self.ncas_sub):
            raise ValueError("h1eff must contain one block for every fragment/cell")
        
        for ifrag, (h1fr, ncas) in enumerate(zip(h1eff, self.ncas_sub)):
            _check_shape(
                h1fr, (self.nroots, 2, ncas, ncas),
                label=f"h1fr_{ifrag}",
            )

        self.h1frs = h1eff
        self.eri_cas = h2eff

    def _init_eri_(self, eris=None):
        """Attach lazy block-MO ERI accessors for orbital response.

        The default periodic ERI object keeps the ppaa, papa, and paap
        blocks in memory when they fit in max_memory, and otherwise stores
        them on disk. eri_paaa remains an accessor rather than
        a materialized supercell tensor. Level one also constructs the compact
        core-orbital intermediates used by the analytic Hessian diagonal.
        """
        self._reset_response_caches()
        if eris is None:
            eris = _ERIS(
                self.las, self.mo_coeff, method="direct", level=1,
            )
        for name in ("ppaa", "papa", "paap", "paaa"):
            if not callable(getattr(eris, name, None)):
                raise TypeError(f"eris.{name} must be callable")
        self.cas_type_eris = eris
        self.eris = eris
        self.eri_paaa = eris.paaa

    def _get_response_einsum_paths(self, kind):
        """Cache contraction instructions by loop type and orbital dimensions.

        Shape-only operands are views of a single scalar. Path planning does
        not evaluate them or allocate integral tensors. Cached paths are
        independent of tensor values, so they remain valid within a keyframe.
        """
        cache = getattr(self, "_response_einsum_paths", None)
        if cache is None:
            cache = self._response_einsum_paths = {}
        key = (kind, self.nmo, self.ncas)
        if key not in cache:
            m, a = self.nmo, self.ncas
            integral_shapes = ((m, m, a, a), (m, a, m, a), (m, a, a, m))
            cumulant_shape = (a,) * 4
            if kind == "cumulant":
                expressions = (
                    "pxst,xr,qrst->pq", 
                    "sx,prxt,qrst->pq",
                    "prsx,xt,qrst->pq",
                )
                shapes = (
                    (integral_shapes[0], (m, a), cumulant_shape),
                    ((a, m), integral_shapes[1], cumulant_shape),
                    (integral_shapes[2], (m, a), cumulant_shape),
                )
            elif kind == "cross":
                expressions = (
                    "pq,pxst,qrst->xr", 
                    "pq,prxt,qrst->sx", 
                    "pq,prsx,qrst->xt",
                )
                shapes = tuple(((m, a), shape, cumulant_shape) for shape in integral_shapes)
            else:
                raise ValueError(f"Unknown response contraction kind: {kind}")
            
            scalar = np.empty((), dtype=np.complex128)
            
            cache[key] = tuple(
                np.einsum_path(
                    expression, *(np.broadcast_to(scalar, shape) 
                                  for shape in operands),
                    optimize=True,
                )[0]
                for expression, operands in zip(expressions, shapes)
            )
        return cache[key]

    def _get_cascm2_kpts(self, kconserv):
        """Reuse the reference cumulant blocks until cascm2 or mo_phase changes.

        The cache remembers the array objects it was built from and is
        rebuilt when either attribute is rebound. Both arrays are marked
        read-only, so an in-place edit raises ValueError instead of leaving
        the cache stale; assign a new array to change them.
        """
        cached = getattr(self, "_cascm2_kpts_cache", None)
        source = getattr(self, "_cascm2_kpts_source", None)
        if (cached is None or source is None
                or source[0] is not self.cascm2
                or source[1] is not self.mo_phase):
            cumulant = self.cascm2
            bloch_dm1s = getattr(self, "_bloch_casdm1s", None)
            if bloch_dm1s is not None and not np.array_equal(bloch_dm1s, self.casdm1s):
                cumulant = _active_cumulant(self.casdm2, bloch_dm1s)
            cached = transform_casdm2_kpts(
                cumulant, self.mo_phase, kconserv,
                kmesh=getattr(self, "kmesh", None),
            )
            self._cascm2_kpts_cache = cached
            self._cascm2_kpts_source = (self.cascm2, self.mo_phase)
        return cached

    def _init_orb_(self, mo_phase=None):
        """Build the reference generalized Fock matrix in block-MO form."""
        self._reset_response_caches()

        if mo_phase is None:
            mo_act_kpts = self.mo_coeff[:, :, self.ncore:self.nocc]
            mo_phase = get_wannier_orbs(
                self.las._scf, self.kmesh, mo_act_kpts,
            )[-1]
        # Private copy, read-only: see _get_cascm2_kpts.
        self.mo_phase = np.array(mo_phase)
        self.mo_phase.setflags(write=False)
        self._cascm2_kpts_cache = None
        self._cascm2_kpts_source = None

        _check_shape(
            self.mo_phase, (self.nkpts, self.ncas, self.ncastot),
            label="mo_phase",
        )

        dtype = np.result_type(
            self.h1s.dtype, self.dm1s.dtype, self.cascm2.dtype,
        )

        self.fock1 = np.empty(
            (self.nkpts, self.nmo, self.nmo), dtype=dtype,
        )
        for k in range(self.nkpts):
            self.fock1[k] = sum(
                self.h1s[s, k] @ self.dm1s[s, k]
                for s in range(2)
            )

        kconserv = kpts_helper.get_kconserv(
            self.las._scf.cell, self.kpts,
        )
        active = slice(self.ncore, self.nocc)
        cascm2_blocks = self._get_cascm2_kpts(kconserv)
        for k1, k2, k3 in kpts_helper.loop_kkk(self.nkpts):
            k4 = kconserv[k1, k2, k3]
            cascm2_kpts = cascm2_blocks[k1, k2, k3]
            # Previous per-block transform, retained for reference:
            # cascm2_kpts = _get_casdm2_kpts(
            #     self.cascm2, self.mo_phase, (k1, k2, k3, k4),
            # )
            paaa_kpts = self.eri_paaa(k1, k2, k3)
            _check_shape(
                paaa_kpts,
                (self.nmo, self.ncas, self.ncas, self.ncas),
                label="paaa_kpts",
            )
            self.fock1[k1][:, active] += np.tensordot(
                paaa_kpts, cascm2_kpts,
                axes=((1, 2, 3), (1, 2, 3)),
            )

    def _init_ci_(self):
        """Cache local Hamiltonian actions, energies, and CI residuals."""
        self.linkstrl = []
        self.linkstr = []
        for fcibox, norb, nelec in zip(
                self.fciboxes, self.ncas_sub, self.nelecas_sub):
            # Complex FCI use ordinary link tables without
            # molecular lower-triangular index packing.
            linkstr = fcibox.states_gen_linkstr(norb, nelec, False)
            self.linkstrl.append(linkstr)
            self.linkstr.append(linkstr)
        hc0 = self.Hci_all(None, self.h1frs, self.eri_cas, self.ci)
        self.e0 = [
            [np.vdot(c, hc) for c, hc in zip(ci_r, hc_r)]
            for ci_r, hc_r in zip(self.ci, hc0)
        ]
        self.hci0 = [
            [
                hc - energy * c
                for hc, energy, c in zip(hc_r, e_r, ci_r)
            ]
            for hc_r, e_r, ci_r in zip(hc0, self.e0, self.ci)
        ]

    def make_tdm1s_sub(self, ci1):
        """Build the first-order spin 1-RDM generated by a CI step.

        Returns:
            tdm1s: ndarray of shape (nroots, 2, ncastot, ncastot)
                Hermitian root-resolved transition density in the complete
                Wannier active space.
        """
        return self._make_tdm1s2c_sub(ci1, with_cumulant=False)[0]

    def make_tdm1s2c_sub(self, ci1):
        """Build complex CI transition 1-RDMs and the effective cumulant.

        Returns:
            tdm1, tdm2: tuple
                Hermitian root-resolved spin 1-RDMs and the state-averaged
                effective transition cumulant in the Wannier active space.
        """
        return self._make_tdm1s2c_sub(ci1, with_cumulant=True)

    def _make_tdm1s2c_sub(self, ci1, with_cumulant):
        """
        Implement the shared one- and two-body CI density builders.
        """

        dtype = np.result_type(self.eri_cas.dtype, np.complex128)
        tdm1rs_one_sided = np.zeros(
            (self.nroots, 2, self.ncastot, self.ncastot), dtype=dtype,
        )

        if with_cumulant:
            tdm2_one_sided = np.zeros((self.ncastot,) * 4, dtype=dtype,)

        for ifrag, (fcibox, norb, nelec, c1_r, c0_r) in enumerate(zip(
                self.fciboxes, self.ncas_sub, self.nelecas_sub,
                ci1, self.ci)):
            
            i = int(np.sum(self.ncas_sub[:ifrag]))
            j = i + int(norb)
            linkstr = None if self.linkstr is None else self.linkstr[ifrag]

            state_arg = fcibox._state_args
            solver_arg = fcibox._solver_args

            nelec_by_solver = [
                fcibox._get_nelec(solver, nelec)
                for solver in fcibox.fcisolvers
            ]

            collect_args = (
                state_arg(c1_r),
                state_arg(c0_r),
                norb,
                solver_arg(nelec_by_solver),
            )
            collect_kwargs = {"link_index": solver_arg(linkstr)}
            contraction = "trans_rdm12s" if with_cumulant else "trans_rdm1s"

            try:
                transition_rdm_r = list(fcibox._collect(
                    contraction, *collect_args, **collect_kwargs,
                ))
            except AttributeError as err:
                # Fall back for builds predating compiled complex transition
                # density symbols.
                missing_symbol = str(err)
                if not any(name in missing_symbol for name in (
                        "FCItrans_rdm1", "FCItdm12")):
                    raise
                transition_rdm_r = list(fcibox._collect(
                    contraction + "_py", *collect_args, **collect_kwargs,
                ))

            if len(transition_rdm_r) != self.nroots:
                msg = (
                    f"fragment {ifrag} produced {len(transition_rdm_r)} "
                    f"transition densities for {self.nroots} roots"
                )
                raise ValueError(msg)

            for iroot, (transition_rdm, c1, c0, dm1s_ref) in enumerate(zip(
                    transition_rdm_r, c1_r, c0_r,
                    self.casdm1frs[ifrag])):
                if with_cumulant:
                    dm1s, dm2s = transition_rdm
                else:
                    dm1s = transition_rdm
                overlap = np.vdot(c1, c0)
                # Match the <p^+ q> convention of casdm1frs; transposing
                # changes orbital indices without conjugating the overlap.
                tdm1s = np.stack(dm1s, axis=0).swapaxes(-1, -2)
                tdm1s = tdm1s - overlap * dm1s_ref
                tdm1rs_one_sided[iroot, :, i:j, i:j] = tdm1s

                if with_cumulant:
                    dm2_ref = np.asarray(self.casdm2fr[ifrag][iroot])
                    _check_shape(
                        dm2_ref, (norb,) * 4,
                        label=f"casdm2fr[{ifrag}][{iroot}]",
                    )
                    tdm2 = sum(np.asarray(block) for block in dm2s)
                    tdm2 = (tdm2 - overlap * dm2_ref) / 2.0
                    tdm2_one_sided[i:j, i:j, i:j, i:j] += (
                        self.weights[iroot] * tdm2
                    )

        tdm1rs = (
            tdm1rs_one_sided
            + tdm1rs_one_sided.swapaxes(-1, -2).conj()
        )
        if not with_cumulant:
            return tdm1rs, None

        tcm2 = self._make_effective_transition_cumulant(
            tdm1rs_one_sided, tdm2_one_sided,
        )
        return tdm1rs, tcm2

    def _make_effective_transition_cumulant(
            self, tdm1rs_one_sided, tdm2_one_sided):
        """Construct the complex state-averaged effective CI cumulant.

        Both inputs are the one-sided <c1|...|c0> quantities after
        reference-overlap subtraction. tdm2_one_sided contains the
        explicitly correlated same-fragment transition blocks. The
        inter-fragment product-state Coulomb and same-spin exchange blocks
        are differentiated explicitly before the cumulant decomposition.
        The mean-field subtraction differentiates the cell-averaged
        density used by the k-diagonal JK response.
        """

        tdm1rs_one_sided = np.asarray(tdm1rs_one_sided)
        tdm2_one_sided = np.asarray(tdm2_one_sided)

        _check_shape(
            tdm1rs_one_sided,
            (self.nroots, 2, self.ncastot, self.ncastot),
            label="one_sided_transition_dm1rs",
        )

        _check_shape(
            tdm2_one_sided, (self.ncastot,) * 4,
            label="one_sided_transition_dm2",
        )

        _check_shape(
            self.casdm1s, (2, self.ncastot, self.ncastot),
            label="casdm1s",
        )
        weights = np.asarray(self.weights)
        _check_shape(weights, (self.nroots,), label="state_average_weights")

        tdm1rs = (
            tdm1rs_one_sided
            + tdm1rs_one_sided.conj().transpose(0, 1, 3, 2)
        )

        # Complete the same-fragment transition 2-RDM blocks. Starting from
        # half of <c1|Gamma|c0>, the first operation supplies its Hermitian
        # partner and the second supplies electron-pair exchange for both.
        tdm2 = np.array(tdm2_one_sided, copy=True)
        tdm2 += tdm2.conj().transpose(1, 0, 3, 2)
        tdm2 += tdm2.transpose(2, 3, 0, 1)

        # Differentiate the off-diagonal product-state blocks constructed by
        # LASCI.make_casdm2. Use the full fragment densities in these 2-RDM
        # derivatives before subtracting the cell-averaged mean field.
        offsets = np.cumsum(np.concatenate(([0], self.ncas_sub))).astype(int)
        for ifrag in range(len(self.ncas_sub)):
            i, j = offsets[ifrag:ifrag + 2]
            tdm1s_i = tdm1rs[:, :, i:j, i:j]
            dm1s_i = np.asarray(self.casdm1frs[ifrag])

            _check_shape(
                dm1s_i,
                (self.nroots, 2, j - i, j - i),
                label=f"casdm1frs[{ifrag}]",
            )
            for jfrag in range(ifrag + 1, len(self.ncas_sub)):
                k, l = offsets[jfrag:jfrag + 2]
                tdm1s_j = tdm1rs[:, :, k:l, k:l]
                dm1s_j = np.asarray(self.casdm1frs[jfrag])
                _check_shape(
                    dm1s_j,
                    (self.nroots, 2, l - k, l - k),
                    label=f"casdm1frs[{jfrag}]",
                )

                coulomb = np.einsum(
                    "r,rij,rkl->ijkl",
                    weights, tdm1s_i.sum(axis=1), dm1s_j.sum(axis=1),
                    optimize=True,
                )
                coulomb += np.einsum(
                    "r,rij,rkl->ijkl",
                    weights, dm1s_i.sum(axis=1), tdm1s_j.sum(axis=1),
                    optimize=True,
                )
                tdm2[i:j, i:j, k:l, k:l] = coulomb
                tdm2[k:l, k:l, i:j, i:j] = coulomb.transpose(2, 3, 0, 1)

                exchange = np.zeros(
                    (j - i, l - k, l - k, j - i),
                    dtype=np.result_type(
                        tdm2.dtype, dm1s_i.dtype, dm1s_j.dtype,
                    ),
                )
                for spin in range(2):
                    exchange += np.einsum(
                        "r,rij,rkl->ilkj",
                        weights, tdm1s_i[:, spin], dm1s_j[:, spin],
                        optimize=True,
                    )
                    exchange += np.einsum(
                        "r,rij,rkl->ilkj",
                        weights, dm1s_i[:, spin], tdm1s_j[:, spin],
                        optimize=True,
                    )
                tdm2[i:j, k:l, k:l, i:j] = -exchange
                tdm2[k:l, i:j, i:j, k:l] = (
                    -exchange.conj().transpose(1, 0, 3, 2)
                )

        tdm1s = np.einsum(
            "r,rspq->spq", weights, tdm1rs, optimize=True,
        )
        nkpts = len(self.ncas_sub)
        bloch_dm1s = _cell_average_dm1s(self.casdm1s, nkpts)
        tdm1s = _cell_average_dm1s(tdm1s, nkpts)
        dm1 = bloch_dm1s.sum(axis=0)
        tdm1 = tdm1s.sum(axis=0)
        tcm2 = tdm2 - np.multiply.outer(tdm1, dm1)
        tcm2 -= np.multiply.outer(dm1, tdm1)
        for transition_spin_dm, spin_dm in zip(tdm1s, bloch_dm1s):
            tcm2 += np.multiply.outer(
                transition_spin_dm, spin_dm,
            ).transpose(0, 3, 2, 1)
            tcm2 += np.multiply.outer(
                spin_dm, transition_spin_dm,
            ).transpose(0, 3, 2, 1)
        _check_shape(
            tcm2, (self.ncastot,) * 4,
            label="transition_cumulant",
        )
        return tcm2

    def _transition_dm1s_to_block(self, tdm1rs):
        """Transform the state-averaged CI transition 1-RDM to block MOs.

        tdm1rs is root resolved in the complete Wannier active space.
        The returned density has shape (2, nkpts, nmo, nmo) and is zero
        outside its active-active blocks. This routine performs only state
        averaging, the RDM-to-AO density transpose, and basis transformation;
        the factor-of-two convention of the orbital-CI Hessian action is
        applied by its eventual caller.
        """
        tdm1rs = np.asarray(tdm1rs)
        weights = np.asarray(self.weights)
        _check_shape(
            tdm1rs,
            (self.nroots, 2, self.ncastot, self.ncastot),
            label="transition_dm1rs",
        )
        _check_shape(
            weights, (self.nroots,), label="state_average_weights",
        )
        _check_shape(
            self.mo_phase,
            (self.nkpts, self.ncas, self.ncastot),
            label="mo_phase",
        )

        tdm1s_wannier = np.einsum(
            "r,rspq->spq", weights, tdm1rs, optimize=True,
        )
        tdm1s_active_block = np.einsum(
            "kap,sqp,kbq->skab",
            self.mo_phase, tdm1s_wannier, self.mo_phase.conj(),
            optimize=True,
        )
        dtype = np.result_type(
            tdm1rs.dtype, self.mo_phase.dtype, weights.dtype,
        )
        tdm1s_block = np.zeros(
            (2, self.nkpts, self.nmo, self.nmo), dtype=dtype,
        )
        active = slice(self.ncore, self.nocc)
        tdm1s_block[:, :, active, active] = tdm1s_active_block
        return tdm1s_block

    def _transition_cumulant_to_block_fock(self, tcm2):
        """Transform and contract a Wannier CI transition cumulant.

        Each transformed block retains bra-ket-bra-ket order and therefore
        uses k1 - k2 + k3 - k4 = G. The returned generalized-Fock
        contribution has shape (nkpts, nmo, nmo) and is nonzero only in
        its active columns. As with the transition 1-RDM transformation, no
        orbital-Hessian factor of two is applied here.
        """
        tcm2 = np.asarray(tcm2)
        _check_shape(
            tcm2, (self.ncastot,) * 4,
            label="transition_cumulant",
        )
        _check_shape(
            self.mo_phase,
            (self.nkpts, self.ncas, self.ncastot),
            label="mo_phase",
        )
        dtype = np.result_type(
            tcm2.dtype, self.mo_phase.dtype, self.eri_cas.dtype,
        )
        fock_response = np.zeros(
            (self.nkpts, self.nmo, self.nmo), dtype=dtype,
        )
        active = slice(self.ncore, self.nocc)
        kconserv = kpts_helper.get_kconserv(
            self.las._scf.cell, self.kpts,
        )
        tcm2_blocks = transform_casdm2_kpts(
            tcm2, self.mo_phase, kconserv, kmesh=getattr(self, "kmesh", None),
        )
        # Previous per-block version:
        # for k1, k2, k3 in kpts_helper.loop_kkk(self.nkpts):
        #     k4 = kconserv[k1, k2, k3]
        #     tcm2_kpts = _get_casdm2_kpts(
        #         tcm2, self.mo_phase, (k1, k2, k3, k4),
        #     )
        loop_log = lib.logger.new_logger(self.las)
        loop_t0 = (lib.logger.process_clock(), lib.logger.perf_counter())
        for k1, k2, k3 in kpts_helper.loop_kkk(self.nkpts):
            k4 = kconserv[k1, k2, k3]
            tcm2_kpts = tcm2_blocks[k1, k2, k3]
            _check_shape(
                tcm2_kpts, (self.ncas,) * 4,
                label=f"transition_cumulant_kpts[{k1},{k2},{k3}]",
            )
            paaa = self.eri_paaa(k1, k2, k3)
            _check_shape(
                paaa,
                (self.nmo, self.ncas, self.ncas, self.ncas),
                label=f"paaa[{k1},{k2},{k3}]",
            )
            fock_response[k1][:, active] += np.tensordot(
                paaa, tcm2_kpts,
                axes=((1, 2, 3), (1, 2, 3)),
            )
        loop_log.timer("k-LASSCF transition cumulant Fock loop", *loop_t0)
        return fock_response

    def get_h1eff_response(
            self, tdm1rs, tdm1s_block=None, veff_block=None):
        """Build the effective one-electron response from other cells.

        This follows :func:`pbc.mcscf.klasci.h1e_for_las` term by term.  The
        state-averaged transition density first passes through the periodic
        AO JK builder. Root- and cell-specific deviations from the translation
        average and the final self-fragment subtraction are then contracted
        with the Wannier active-space ERIs.
        """
        tdm1rs = np.asarray(tdm1rs)
        _check_shape(
            tdm1rs, (self.nroots, 2, self.ncastot, self.ncastot),
            label="tdm1rs",
        )

        active = slice(self.ncore, self.nocc)
        if tdm1s_block is None:
            tdm1s_block = self._transition_dm1s_to_block(tdm1rs)
        if veff_block is None:
            veff_block = self._get_ci_veff_response(tdm1s_block)
        veff_wannier = np.asarray([
            _convert_h1e_mo_k_to_wann(
                self.las._scf, self.kmesh,
                veff_block[spin, :, active, active],
            )
            for spin in range(2)
        ])

        weights = np.asarray(self.weights)
        tdm1s_average = np.einsum(
            "r,rspq->spq", weights, tdm1rs, optimize=True,
        )
        tdm1s_cell_average = _cell_average_dm1s(tdm1s_average, self.nkpts)
        tdm1rs_delta = tdm1rs - tdm1s_cell_average[None]
        eri = self.eri_cas
        v1rs = np.tensordot(
            tdm1rs_delta, eri, axes=((2, 3), (2, 3)),
        )
        v1rs += v1rs[:, ::-1]
        v1rs -= np.tensordot(
            tdm1rs_delta, eri, axes=((2, 3), (2, 1)),
        )
        v1rs += veff_wannier[None]

        h1frs = []
        for ifrag, norb in enumerate(self.ncas_sub):
            i = int(np.sum(self.ncas_sub[:ifrag]))
            j = i + int(norb)
            dm1rs_i = tdm1rs[:, :, i:j, i:j]
            h2_i = eri[i:j, i:j, i:j, i:j]

            v1rs_i = np.tensordot(
                dm1rs_i, h2_i,
                axes=((2, 3), (2, 3)),
            )
            v1rs_i += v1rs_i[:, ::-1]
            v1rs_i -= np.tensordot(
                dm1rs_i, h2_i,
                axes=((2, 3), (2, 1)),
            )

            h1frs.append(
                v1rs[:, :, i:j, i:j] - v1rs_i
            )

        return h1frs

    def ci_response_diag(self, ci1):
        """Apply the same-cell blocks of the CI Hessian.

        This is the complex generalization of the molecular CI-diagonal
        response. Both the input and output are projected relative to the
        current CI vector using the Hermitian inner product.
        """
        ci2 = self.Hci_all(
            [[-energy for energy in energy_r] for energy_r in self.e0],
            self.h1frs,
            self.eri_cas,
            ci1,
        )

        response = []
        for ci2_r, ci1_r, ci0_r, residual_r in zip(
                ci2, ci1, self.ci, self.hci0):
            response_r = []
            for hc1, c1, c0, residual in zip(
                    ci2_r, ci1_r, ci0_r, residual_r):
                output_overlap = np.vdot(residual, c1)
                input_overlap = np.vdot(c0, c1)
                response_r.append(2.0 * (
                    hc1
                    - output_overlap * c0
                    - input_overlap * residual
                ))
            response.append(response_r)

        return response

    def _get_Hci_diag(self):
        """Build the CI preconditioner diagonal in packed CSF coordinates."""
        hci_diag = []
        for ifrag, (fcibox, norb, nelec, h1rs, transformers) in enumerate(zip(
                self.fciboxes, self.ncas_sub, self.nelecas_sub,
                self.h1frs, self.ci_transformers)):
            if ifrag in self.frozen_ci:
                continue
            i = int(np.sum(self.ncas_sub[:ifrag]))
            j = i + int(norb)
            h2 = self.eri_cas[i:j, i:j, i:j, i:j]
            hdiag_csf_r = fcibox.states_make_hdiag_csf(
                h1rs, h2, norb, nelec,
            )
            if len(hdiag_csf_r) != len(transformers):
                msg = (
                    f"cell {ifrag} produced {len(hdiag_csf_r)} Hamiltonian "
                    f"diagonals for {len(transformers)} CI roots"
                )
                raise ValueError(msg)

            for iroot, (transformer, hdiag_csf) in enumerate(zip(
                    transformers, hdiag_csf_r)):
                hdiag_csf = np.asarray(transformer.pack_csf(hdiag_csf))
                if hdiag_csf.size != transformer.ncsf:
                    msg = (
                        f"cell {ifrag}, root {iroot} packed Hamiltonian "
                        f"diagonal has size {hdiag_csf.size}; expected "
                        f"{transformer.ncsf}"
                    )
                    raise ValueError(msg)

                hci_diag.append(hdiag_csf.reshape(-1))

        return hci_diag

    def _get_Horb_diag_matvec(self):
        """Return the reference orbital diagonal from Hessian matvecs.

        The periodic orbital-orbital response is complex and uses disk-backed
        ERIs. Reconstructing its diagonal from unit orbital directions gives
        an exact reference for the analytic preconditioner, including the
        kappa2/2 packing convention. The result is cached because the
        Hessian intermediates are immutable for the operator's lifetime.
        """
        cached = getattr(self, "_Horb_diag_matvec_cache", None)
        if cached is not None:
            return np.array(cached, copy=True)

        nvar_orb = self.ugg.nvar_orb
        if nvar_orb == 0:
            diagonal = np.empty(0, dtype=np.complex128)
        else:
            diagonal = np.empty(nvar_orb, dtype=np.complex128)
            unit = np.zeros(nvar_orb, dtype=np.complex128)
            for index in range(nvar_orb):
                unit[index] = 1.0
                kappa = self.ugg.unpack_orb(unit)
                response = np.asarray(
                    self._orbital_hessian_response(kappa)
                )
                _check_shape(
                    response, np.shape(kappa),
                    label=f"orbital_hessian_response[{index}]",
                )
                packed_response = np.asarray(
                    self.ugg.pack_orb(response / 2.0)
                ).reshape(-1)
                _check_shape(
                    packed_response, (nvar_orb,),
                    label=f"packed_orbital_hessian_response[{index}]",
                )
                diagonal[index] = packed_response[index]
                unit[index] = 0.0

        self._Horb_diag_matvec_cache = np.array(diagonal, copy=True)
        return diagonal

    def _get_external_diagonal_integrals(self, casdm1_kpts, dtype):
        """Integral contractions entering the external orbital diagonal.

        Returns vhf_c (nk,nmo,nmo), j_pc and k_pc (nk,nmo,ncore), jkcaa
        (nk,nocc,ncas) and hdm2_diag (nk,nmo,ncas).
        """
        nkpts, nmo, ncore = self.nkpts, self.nmo, self.ncore
        nocc, ncas = self.nocc, self.ncas
        vhf_c = np.asarray(self.eris.vhf_c, dtype=dtype)
        _check_shape(vhf_c, (nkpts, nmo, nmo), label="vhf_c")
        j_pc = np.asarray(self.eris.j_pc, dtype=dtype)
        k_pc = np.asarray(self.eris.k_pc, dtype=dtype)
        _check_shape(j_pc, (nkpts, nmo, ncore), label="j_pc")
        _check_shape(k_pc, (nkpts, nmo, ncore), label="k_pc")

        kconserv = kpts_helper.get_kconserv(
            self.las._scf.cell, self.kpts,
        )
        casdm2_kpts = transform_casdm2_kpts(
            self.casdm2, self.mo_phase, kconserv,
            kmesh=getattr(self, "kmesh", None),
        )

        def get_casdm2(k1, k2, k3):
            return casdm2_kpts[k1, k2, k3]

        # Previous lazy per-block version:
        # casdm2_kpts = {}
        #
        # def get_casdm2(k1, k2, k3):
        #     key = (k1, k2, k3)
        #     if key not in casdm2_kpts:
        #         k4 = kconserv[k1, k2, k3]
        #         casdm2_kpts[key] = _get_casdm2_kpts(
        #             self.casdm2, self.mo_phase, (k1, k2, k3, k4),
        #         )
        #     return casdm2_kpts[key]

        jkcaa = np.zeros((nkpts, nocc, ncas), dtype=dtype)
        for k in range(nkpts):
            ppaa = self.eris.ppaa(k, k, k)[:nocc, :nocc]
            paap = self.eris.paap(k, k, k)[:nocc, :, :, :nocc]
            papa = self.eris.papa(k, k, k)[:nocc, :, :nocc]
            bra_ket_pair = -2.0 * np.einsum(
                "ppuv,uv->pu", ppaa, casdm1_kpts[k], optimize=True,
            )
            bra_ket_pair += 4.0 * np.einsum(
                "puvp,uv->pu", paap, casdm1_kpts[k], optimize=True,
            )
            # For complex Bloch orbitals, the two members of the conjugate
            # bra/ket pair contribute through their Hermitian average.
            jkcaa[k] += bra_ket_pair.real
            jkcaa[k] += 2.0 * np.einsum(
                "pupv,uv->pv", papa, casdm1_kpts[k], optimize=True,
            )

        hdm2_diag = np.zeros((nkpts, nmo, ncas), dtype=dtype)
        for k in range(nkpts):
            for kw in range(nkpts):
                # papa[p,w,q,x] D2[u,w,v,x] -> (p,u,q,v), with
                # k labels (k,kw,k,kw).
                papa = self.eris.papa(k, kw, k)
                dm2 = get_casdm2(k, kw, k)
                hdm2_diag[k] += np.einsum(
                    "pwpx,uwux->pu", papa, dm2, optimize=True,
                )

                # ppaa[k,k,kw,kw] D2[kw,kw,k,k] -> (p,u,q,v).
                ppaa = self.eris.ppaa(k, k, kw)
                dm2 = get_casdm2(kw, kw, k)
                hdm2_diag[k] += np.einsum(
                    "ppwx,wxuu->pu", ppaa, dm2, optimize=True,
                ).conj()

                # paap[p,w,x,q] D2[u,w,x,v] -> (p,u,q,v), with
                # k labels (k,kw,kw,k).
                paap = self.eris.paap(k, kw, kw)
                dm2 = get_casdm2(k, kw, kw)
                hdm2_diag[k] += np.einsum(
                    "pwxp,uwxu->pu", paap, dm2, optimize=True,
                ).conj()
        return vhf_c, j_pc, k_pc, jkcaa, hdm2_diag

    def _get_Horb_diag_external(self):
        """Return analytic diagonals for block-MO external rotations.

        This is the momentum-resolved counterpart of the molecular
        core-active, core-virtual, and active-virtual diagonal formulas. It
        follows the complex periodic construction in mc1step.gen_g_hop
        but contracts only the (p,u,p,u) elements needed by the diagonal,
        rather than materializing its three large hdm2 tensors.

        The returned vector follows the external prefix of the UGG ordering.
        Active-active coordinates are handled separately.
        """
        cached = getattr(self, "_Horb_diag_external_cache", None)
        if cached is not None:
            return np.array(cached, copy=True)

        nkpts = self.nkpts
        nmo = self.nmo
        ncore = self.ncore
        nocc = self.nocc
        ncas = self.ncas
        active = slice(ncore, nocc)
        dtype = np.result_type(
            self.hcore.dtype, self.h1s.dtype, self.dm1s.dtype,
            self.fock1.dtype, self.casdm2.dtype, np.complex128,
        )

        dm1 = np.asarray(self.dm1s.sum(axis=0), dtype=dtype)
        casdm1_kpts = dm1[:, active, active]
        # The spin average is J[D] - K[D]/2, which is the spin-free potential
        # entering the periodic CASSCF diagonal even when the stored LASSCF
        # effective potentials are spin resolved.
        vhf_ca = (self.h1s[0] + self.h1s[1]) / 2.0 - self.hcore

        vhf_c, j_pc, k_pc, jkcaa, hdm2_diag = (
            self._get_external_diagonal_integrals(casdm1_kpts, dtype))

        hdiag = np.zeros((nkpts, nmo, nmo), dtype=dtype)
        for k in range(nkpts):
            one_body = np.einsum(
                "ii,jj->ij", self.hcore[k], dm1[k], optimize=True,
            )
            one_body -= self.hcore[k] * dm1[k]
            hdiag[k] = one_body + one_body.conj().T

            fock_diag = self.fock1[k].diagonal().real
            hdiag[k] -= fock_diag + fock_diag[:, None]
            diagonal_indices = np.arange(nmo)
            hdiag[k][diagonal_indices, diagonal_indices] += 2.0 * fock_diag

            potential_diag = vhf_ca[k].diagonal().real
            hdiag[k][:, :ncore] += 2.0 * potential_diag[:, None]
            hdiag[k][:ncore] += 2.0 * potential_diag
            core_indices = np.arange(ncore)
            hdiag[k][core_indices, core_indices] -= (
                4.0 * potential_diag[:ncore]
            )

            core_active = np.einsum(
                "ii,jj->ij", vhf_c[k], casdm1_kpts[k],
                optimize=True,
            )
            hdiag[k][:, active] += core_active
            hdiag[k][active, :] += core_active.conj().T
            active_active = -vhf_c[k][active, active] * casdm1_kpts[k]
            hdiag[k][active, active] += (
                active_active + active_active.conj().T
            )

            core_eri = 6.0 * k_pc[k] - 2.0 * j_pc[k]
            hdiag[k][ncore:, :ncore] += core_eri[ncore:]
            hdiag[k][:ncore, ncore:] += core_eri[ncore:].conj().T

            hdiag[k][:nocc, active] -= jkcaa[k]
            hdiag[k][active, :nocc] -= jkcaa[k].conj().T
            hdiag[k][:, active] += hdm2_diag[k]
            hdiag[k][active, :] += hdm2_diag[k].conj().T

        diagonal = np.asarray(
            hdiag[self.ugg.uniq_orb_idx], dtype=dtype,
        ).reshape(-1) / 2.0
        _check_shape(
            diagonal, (self.ugg.nvar_orb_external,),
            label="external_orbital_hessian_diagonal",
        )
        self._Horb_diag_external_cache = np.array(diagonal, copy=True)
        return diagonal

    def _get_Horb_active_active(self):
        """Return the projected complex active-active Hessian blocks.

        Active coordinates in the complete map are real. Only their real
        unit directions are evaluated; there are no imaginary partners.
        The returned pair retains the complex-storage interface: for real
        active coordinates both blocks are half of the real Hessian matrix.
        For general complex-coordinate adapters the response is real-linear
        rather than complex-linear. The returned pair
        (H, H_conj) represents
        H @ x + H_conj @ x.conj() exactly. Both blocks are evaluated in
        the projected UGG active-active coordinate basis.
        """
        cached = getattr(self, "_Horb_active_active_cache", None)
        if cached is not None:
            return tuple(np.array(block, copy=True) for block in cached)

        nvar = self.ugg.nvar_orb_active_active
        dtype = np.result_type(self.mo_coeff.dtype, np.complex128)
        response_real = np.empty((nvar, nvar), dtype=dtype)
        real_active = getattr(self.ugg, "active_coordinates_real", False)
        response_imag = np.zeros((nvar, nvar), dtype=dtype)
        unit = np.zeros(nvar, dtype=dtype)
        for index in range(nvar):
            unit[index] = 1.0
            response_real[:, index] = self._apply_Horb_active_active(unit)
            if not real_active:
                unit[index] = 1.0j
                response_imag[:, index] = self._apply_Horb_active_active(unit)
            unit[index] = 0.0

        hessian = (response_real - 1.0j * response_imag) / 2.0
        hessian_conj = (response_real + 1.0j * response_imag) / 2.0
        self._Horb_active_active_cache = (
            np.array(hessian, copy=True),
            np.array(hessian_conj, copy=True),
        )
        return hessian, hessian_conj

    def _get_Horb_diag(self):
        """Return the orbital diagonal in packed UGG ordering.

        Core-active, core-virtual, and active-virtual rotations use the
        analytic momentum-resolved block-MO diagonal. The projected
        active-active slice uses the analytic Wannier Hessian transformed
        into UGG coordinates. :meth:`_get_Horb_diag_matvec` remains available
        as an independent regression reference.
        """
        pieces = [self._get_Horb_diag_external()]
        nvar_active = getattr(self.ugg, "nvar_orb_active_active", 0)
        if nvar_active:
            hessian, hessian_conj = self._get_Horb_active_active()
            pieces.append(np.diag(hessian + hessian_conj))
        diagonal = np.concatenate(pieces)
        _check_shape(
            diagonal, (self.ugg.nvar_orb,),
            label="orbital_hessian_diagonal",
        )
        return diagonal

    def _get_Hdiag(self):
        """Return the full orbital-plus-CI diagonal in packed UGG ordering."""
        horb_diag = self._get_Horb_diag()
        hci_diag = self._get_Hci_diag()
        pieces = [horb_diag]
        pieces.extend(hci_diag)
        if pieces:
            hdiag = np.concatenate(pieces)
        else:
            hdiag = np.empty(0, dtype=np.complex128)

        _check_shape(
            hdiag, (self.ugg.nvar_tot,), label="Hdiag",
        )
        return hdiag

    def get_grad(self):
        """Return the periodic complex gradient in packed UGG ordering."""
        gorb = self.fock1 - self.fock1.conj().transpose(0, 2, 1)
        gci = [
            [2.0 * residual for residual in residual_r]
            for residual_r in self.hci0
        ]
        pack_gradient = getattr(self.ugg, "pack_gradient", self.ugg.pack)
        gradient = np.asarray(pack_gradient(gorb, gci)).reshape(-1)
        _check_shape(
            gradient, (self.ugg.nvar_tot,), label="gradient",
        )
        return gradient

    def _update_mo(self, kappa):
        """Apply one packed-coordinate orbital step at every k-point.

        ugg.unpack_orb returns the full anti-Hermitian matrix associated
        with the independent lower-triangular coordinates. As in molecular
        LASSCF, the corresponding orbital generator is kappa / 2; using
        the full matrix in the exponential would apply twice the requested
        step.
        """
        kappa = np.asarray(kappa)
        _check_shape(
            kappa, (self.nkpts, self.nmo, self.nmo), label="kappa",
        )
        if not np.all(np.isfinite(kappa)):
            raise ValueError("kappa must contain only finite values")
        antihermitian_error = np.linalg.norm(
            kappa + kappa.conj().transpose(0, 2, 1)
        )
        antihermitian_scale = max(np.linalg.norm(kappa), 1.0)
        if antihermitian_error > 1e-10 * antihermitian_scale:
            msg = (
                "kappa must be anti-Hermitian; relative residual is "
                f"{antihermitian_error / antihermitian_scale:.3e}"
            )
            raise ValueError(msg)

        mo_coeff = np.asarray(self.mo_coeff)
        _check_shape(
            mo_coeff, (self.nkpts, self.nao, self.nmo),
            label="mo_coeff",
        )
        dtype = np.result_type(mo_coeff.dtype, kappa.dtype)
        mo1 = np.empty(mo_coeff.shape, dtype=dtype)
        for k in range(self.nkpts):
            mo1[k] = mo_coeff[k] @ linalg.expm(kappa[k] / 2.0)
        return mo1

    def _update_ci(self, dci):
        """Apply complex CI tangent rotations on normalized CI spheres.

        The component of each trial vector parallel to its reference is
        removed with the complex inner product. The remaining tangent is
        applied through the same great-circle update as molecular LASSCF,
        generalized here to complex determinant coefficients.
        """
        if len(dci) != len(self.ci):
            msg = (
                f"CI step contains {len(dci)} cells; expected "
                f"{len(self.ci)}"
            )
            raise ValueError(msg)

        ci1 = []
        for ifrag, (ci0_r, dci_r) in enumerate(zip(self.ci, dci)):
            if len(dci_r) != len(ci0_r):
                msg = (
                    f"CI step for cell {ifrag} contains {len(dci_r)} roots; "
                    f"expected {len(ci0_r)}"
                )
                raise ValueError(msg)
            ci1_r = []
            for iroot, (ci0, dc) in enumerate(zip(ci0_r, dci_r)):
                ci0 = np.asarray(ci0)
                dc = np.asarray(dc)
                _check_shape(
                    dc, ci0.shape,
                    label=f"dci_{ifrag}_{iroot}",
                )
                if not np.all(np.isfinite(ci0)):
                    msg = (
                        f"reference CI vector for cell {ifrag}, root "
                        f"{iroot} must contain only finite values"
                    )
                    raise ValueError(msg)
                if not np.all(np.isfinite(dc)):
                    msg = (
                        f"CI step for cell {ifrag}, root {iroot} must "
                        "contain only finite values"
                    )
                    raise ValueError(msg)

                dtype = np.result_type(ci0.dtype, dc.dtype)
                reference = np.asarray(ci0, dtype=dtype).reshape(-1)
                tangent = np.asarray(dc, dtype=dtype).reshape(-1)
                reference_norm = np.linalg.norm(reference)
                if not np.isclose(
                        reference_norm, 1.0, atol=1e-8, rtol=1e-8):
                    msg = (
                        f"reference CI vector for cell {ifrag}, root "
                        f"{iroot} has norm {reference_norm}; expected 1"
                    )
                    raise ValueError(msg)

                tangent = tangent - reference * np.vdot(
                    reference, tangent,
                )
                tangent_norm = np.linalg.norm(tangent)
                c1 = (
                    np.cos(tangent_norm) * reference
                    + np.sinc(tangent_norm / np.pi) * tangent
                )
                c1_norm = np.linalg.norm(c1)
                if not np.isfinite(c1_norm) or c1_norm < 1e-14:
                    msg = (
                        f"CI rotation failed for cell {ifrag}, root "
                        f"{iroot}"
                    )
                    raise ValueError(msg)
                c1 = (c1 / c1_norm).reshape(ci0.shape)
                ci1_r.append(c1)
            ci1.append(ci1_r)
        return ci1

    def update_mo_ci(self, x):
        """Apply a combined periodic orbital/CI step without rebuilding ERIs."""
        x = np.asarray(x).reshape(-1)
        _check_shape(x, (self.ugg.nvar_tot,), label="step_vector")
        kappa, dci = self.ugg.unpack(x)
        return self._update_mo(kappa), self._update_ci(dci)

    def update_mo_ci_eri(self, x, h2eff_sub=None):
        """Apply a rotation and rebuild Wannier active-space integrals.

        h2eff_sub is accepted for compatibility with the molecular
        optimizer interface. Periodic active-space integrals cannot generally
        be updated from that old tensor after external orbital rotations, so
        they are recomputed from the updated block MOs. The disk-backed ERI
        blocks are rebuilt when the next periodic Hessian is constructed.
        """
        mo1, ci1 = self.update_mo_ci(x)
        h2eff1 = np.asarray(self.las.get_h2cas(mo1))
        _check_shape(h2eff1, (self.ncastot,) * 4, label="updated_h2eff_sub",)
        return mo1, ci1, h2eff1

    def ci_response_offdiag(self, h1frs_response):
        """Apply the different-cell blocks of the CI Hessian.

        h1frs_response is the effective one-electron response returned by
        :meth:`get_h1eff_response`. It contains no self-cell contribution.
        """
        if len(h1frs_response) != len(self.fciboxes):
            msg = (
                f"h1frs_response contains {len(h1frs_response)} cells; "
                f"expected {len(self.fciboxes)}"
            )
            raise ValueError(msg)

        response = []
        for ifrag, (fcibox, norb, nelec, h1rs, ci0_r) in enumerate(zip(
                self.fciboxes, self.ncas_sub, self.nelecas_sub,
                h1frs_response, self.ci)):
            h0_r = [0.0] * self.nroots
            zero_h2 = np.zeros((norb,) * 4, dtype=self.eri_cas.dtype)
            linkstrl = (
                None if self.linkstrl is None else self.linkstrl[ifrag]
            )
            response.append(self.Hci(
                fcibox, norb, nelec, h0_r, h1rs, zero_h2, ci0_r,
                linkstrl=linkstrl,
            ))
        response = [
            [
                2.0 * (hc - np.vdot(c0, hc) * c0)
                for hc, c0 in zip(response_r, ci0_r)
            ]
            for response_r, ci0_r in zip(response, self.ci)
        ]
        return response

    def _ci_hessian_response(
            self, ci1, tdm1rs=None, h1frs_response=None):
        """Apply the implemented CI-CI Hessian block to determinant vectors."""
        if tdm1rs is None:
            tdm1rs = self.make_tdm1s_sub(ci1)
        if h1frs_response is None:
            h1frs_response = self.get_h1eff_response(tdm1rs)
        ci2_diag = self.ci_response_diag(ci1)
        ci2_offdiag = self.ci_response_offdiag(h1frs_response)

        return [
            [
                diag + offdiag
                for diag, offdiag in zip(diag_r, offdiag_r)
            ]
            for diag_r, offdiag_r in zip(ci2_diag, ci2_offdiag)
        ]

    def _orbital_ci_hessian_response(
            self, tdm1rs, tcm2, tdm1s_block=None, veff_ci=None):
        """Apply the orbital-output/CI-input Hessian block.

        The transition densities supplied here are already Hermitian
        completed.  The three terms are the one-electron response,
        CI-induced JK response acting on the reference density, and the
        transition-cumulant contraction.  The factor of two belongs here:
        :meth:`_matvec` divides the unpacked orbital response by two when it
        packs the combined Hessian vector, matching the molecular LASSCF
        convention.
        """
        if tdm1s_block is None:
            tdm1s_block = self._transition_dm1s_to_block(tdm1rs)
        if veff_ci is None:
            veff_ci = self._get_ci_veff_response(tdm1s_block)
        cumulant_fock = self._transition_cumulant_to_block_fock(tcm2)
        _check_shape(
            cumulant_fock,
            (self.nkpts, self.nmo, self.nmo),
            label="transition_cumulant_fock",
        )

        dtype = np.result_type(
            tdm1s_block.dtype, veff_ci.dtype, cumulant_fock.dtype,
            self.h1s.dtype, self.dm1s.dtype,
        )
        fock_ci = np.array(cumulant_fock, dtype=dtype, copy=True)
        for k in range(self.nkpts):
            for spin in range(2):
                fock_ci[k] += (
                    self.h1s[spin, k] @ tdm1s_block[spin, k]
                )
                fock_ci[k] += (
                    veff_ci[spin, k] @ self.dm1s[spin, k]
                )

        return 2.0 * (
            fock_ci - fock_ci.conj().transpose(0, 2, 1)
        )

    def _orbital_hamiltonian_response(self, kappa):
        """Differentiate the fragment CI Hamiltonians with the orbitals.

        External rotations are evaluated with the momentum-resolved
        block-MO intermediates and then transformed to the complete Wannier
        active space.  Projected active-active rotations are evaluated
        directly in that Wannier space, where the LAS fragment partition is
        defined.  The returned one- and two-electron operators are the full
        Hermitian first derivatives used by the CI gradient response.
        """
        kappa = np.asarray(kappa)
        _check_shape(
            kappa, (self.nkpts, self.nmo, self.nmo), label="kappa",
        )
        active = slice(self.ncore, self.nocc)
        dtype = np.result_type(
            kappa.dtype, self.h1s.dtype, self.eri_cas.dtype,
            self.mo_phase.dtype, np.complex128,
        )
        h1s_prime = np.zeros(
            (2, self.ncastot, self.ncastot), dtype=dtype,
        )
        h2_prime = np.zeros((self.ncastot,) * 4, dtype=dtype)
        cellavgdm1s = _cell_average_dm1s(self.casdm1s, self.nkpts)

        kappa_external = np.array(kappa, copy=True)
        kappa_external[:, active, active] = 0.0
        if np.any(kappa_external):
            odm1s = -np.einsum(
                "skpr,krq->skpq",
                self.dm1s, kappa_external, optimize=True,
            )
            veff_prime = self._get_veff_response(odm1s)
            h1s_block_prime = np.empty(
                (2, self.nkpts, self.ncas, self.ncas), dtype=dtype,
            )
            for spin in range(2):
                for k in range(self.nkpts):
                    h1s_block_prime[spin, k] = (
                        kappa_external[k].conj().T @ self.h1s[spin, k]
                        + self.h1s[spin, k] @ kappa_external[k]
                        + veff_prime[spin, k]
                    )[active, active]
            h1s_prime += np.einsum(
                "kaP,skab,kbQ->sPQ",
                self.mo_phase.conj(), h1s_block_prime, self.mo_phase,
                optimize=True,
            )

            kconserv = kpts_helper.get_kconserv(
                self.las._scf.cell, self.kpts,
            )
            eri_prime_blocks = np.empty(
                (self.nkpts,) * 3 + (self.ncas,) * 4, dtype=dtype,
            )
            for k1, k2, k3 in kpts_helper.loop_kkk(self.nkpts):
                k4 = kconserv[k1, k2, k3]
                ppaa = self.eris.ppaa(k1, k2, k3)
                papa = self.eris.papa(k1, k2, k3)
                paap = self.eris.paap(k1, k2, k3)
                _check_shape(
                    ppaa,
                    (self.nmo, self.nmo, self.ncas, self.ncas),
                    label=f"ppaa[{k1},{k2},{k3}]",
                )
                _check_shape(
                    papa,
                    (self.nmo, self.ncas, self.nmo, self.ncas),
                    label=f"papa[{k1},{k2},{k3}]",
                )
                _check_shape(
                    paap,
                    (self.nmo, self.ncas, self.ncas, self.nmo),
                    label=f"paap[{k1},{k2},{k3}]",
                )

                eri_block_prime = np.einsum(
                    "pa,pbcd->abcd",
                    kappa_external[k1, :, active].conj(),
                    ppaa[:, active], optimize=True,
                )
                eri_block_prime += np.einsum(
                    "pb,apcd->abcd",
                    kappa_external[k2, :, active],
                    ppaa[active], optimize=True,
                )
                eri_block_prime += np.einsum(
                    "pc,abpd->abcd",
                    kappa_external[k3, :, active].conj(),
                    papa[active], optimize=True,
                )
                eri_block_prime += np.einsum(
                    "pd,abcp->abcd",
                    kappa_external[k4, :, active],
                    paap[active], optimize=True,
                )
                eri_prime_blocks[k1, k2, k3] = eri_block_prime
                # Previous per-block version:
                # h2_prime += np.einsum(
                #     "aP,bQ,abcd,cR,dS->PQRS",
                #     self.mo_phase[k1].conj(), self.mo_phase[k2],
                #     eri_block_prime,
                #     self.mo_phase[k3].conj(), self.mo_phase[k4],
                #     optimize=True,
                # )

            h2_prime += transform_eri_kpts_to_wannier(
                eri_prime_blocks, self.mo_phase, kconserv,
            )

        kappa_active = kappa[:, active, active]
        if np.any(kappa_active):
            rotation_map = self.ugg.active_active_map
            kappa_wannier = rotation_map.bloch_to_wannier(kappa_active)
            h1_wannier = self._active_wannier_intermediates()[0]
            h1_prime = (
                kappa_wannier.conj().T @ h1_wannier
                + h1_wannier @ kappa_wannier
            )
            eri = self.eri_cas
            eri_prime = np.einsum(
                "ap,aqrs->pqrs", kappa_wannier.conj(), eri,
                optimize=True,
            )
            eri_prime += np.einsum(
                "bq,pbrs->pqrs", kappa_wannier, eri,
                optimize=True,
            )
            eri_prime += np.einsum(
                "cr,pqcs->pqrs", kappa_wannier.conj(), eri,
                optimize=True,
            )
            eri_prime += np.einsum(
                "ds,pqrd->pqrs", kappa_wannier, eri,
                optimize=True,
            )
            coulomb_prime = np.tensordot(
                cellavgdm1s, eri_prime, axes=((1, 2), (2, 3)),
            )
            exchange_prime = np.tensordot(
                cellavgdm1s, eri_prime, axes=((1, 2), (2, 1)),
            )
            h1s_prime += (
                h1_prime[None] + coulomb_prime
                + coulomb_prime[::-1] - exchange_prime
            )
            h2_prime += eri_prime

        # Differentiate the same state- and fragment-resolved mean-field
        # construction used by pbc.klasci.h1e_for_las.
        h1rs_prime = np.empty(
            (self.nroots, 2, self.ncastot, self.ncastot), dtype=dtype,
        )
        for iroot in range(self.nroots):
            dm1s = self.casdm1rs[iroot] - cellavgdm1s
            coulomb = np.tensordot(
                dm1s, h2_prime, axes=((1, 2), (2, 3)),
            )
            exchange = np.tensordot(
                dm1s, h2_prime, axes=((1, 2), (2, 1)),
            )
            h1rs_prime[iroot] = (
                h1s_prime + coulomb + coulomb[::-1] - exchange
            )

        h1frs_prime = []
        offsets = np.cumsum(np.concatenate(([0], self.ncas_sub))).astype(int)
        for ifrag in range(len(self.ncas_sub)):
            i, j = offsets[ifrag:ifrag + 2]
            dm1s = np.asarray(self.casdm1frs[ifrag])
            h2_fragment = h2_prime[i:j, i:j, i:j, i:j]
            coulomb = np.tensordot(
                dm1s, h2_fragment, axes=((2, 3), (2, 3)),
            )
            exchange = np.tensordot(
                dm1s, h2_fragment, axes=((2, 3), (2, 1)),
            )
            h1frs_prime.append(
                h1rs_prime[:, :, i:j, i:j]
                - coulomb - coulomb[:, ::-1] + exchange
            )

        return h1frs_prime, h2_prime

    def _ci_orbital_hessian_response(self, kappa):
        """Apply the CI-output/orbital-input Hessian block.

        The Hamiltonian response uses the full generator, whereas optimizer
        orbitals are updated by exp(kappa / 2).  This cancels the factor two
        in the CI energy gradient.
        """
        h1frs_prime, h2_prime = self._orbital_hamiltonian_response(kappa)
        hc = self.Hci_all(None, h1frs_prime, h2_prime, self.ci)
        return [
            [
                hc0 - np.vdot(c0, hc0) * c0
                for hc0, c0 in zip(hc_r, ci0_r)
            ]
            for hc_r, ci0_r in zip(hc, self.ci)
        ]

    def _orbital_hessian_response_block(self, kappa1):
        """Apply the block-MO response contractions without AA correction."""
        odm1s, ocm2 = self._make_orbital_response_dm(kappa1)
        veff_prime = self._get_veff_response(odm1s)
        return self.orbital_response(
            kappa1, odm1s, ocm2, veff_prime,
        )

    def _orbital_hessian_response(self, kappa1):
        """Apply the orbital-orbital Hessian block to kappa1.

        The general block-MO contractions are retained for all external
        sectors.  The contribution from a projected active-active input to
        the active-active output is evaluated by the exact complex Wannier
        formula and replaces the real-orbital one-sided completion in that
        block.
        """
        active = slice(self.ncore, self.nocc)
        kappa_active = np.asarray(kappa1)[:, active, active]
        if not np.any(kappa_active):
            return self._orbital_hessian_response_block(kappa1)

        rotation_map = self.ugg.active_active_map
        kappa_wannier = rotation_map.bloch_to_wannier(kappa_active)
        response_wannier = (
            self._orbital_hessian_response_active_active_wannier(
                kappa_wannier,
            )
        )
        response_active = rotation_map.wannier_to_bloch(response_wannier)

        kappa_external = np.array(kappa1, copy=True)
        kappa_external[:, active, active] = 0.0
        if np.any(kappa_external):
            response_external = self._orbital_hessian_response_block(
                kappa_external,
            )
        else:
            response_external = np.zeros_like(kappa1)
        response_active += response_external[:, active, active]

        active_coordinates = rotation_map.pack(kappa_active)
        if getattr(self.ugg, "active_coordinates_real", False):
            active_coordinates /= np.sqrt(2.0)
        response_cross = self._apply_Horb_active_external_cross(
            active_coordinates,
        )
        x_cross = np.zeros(self.ugg.nvar_orb, dtype=response_cross.dtype)
        x_cross[:self.ugg.nvar_orb_external] = response_cross
        response = response_external + 2.0 * self.ugg.unpack_orb(x_cross)
        response[:, active, active] = response_active
        return response

    def _get_Horb_external_active_cross(self):
        """Return the AA-input/external-output real-coordinate Hessian.

        Complex orbital Hessians are real-linear.  The established block-MO
        response is finite-difference verified for external inputs, including
        its projected active output.  This routine builds that reciprocal
        external-to-active block in real coordinates and transposes it to
        obtain the active-to-external block. Complete-map active coordinates
        have one real component each; external pairs have two.
        """
        cached = getattr(self, "_Horb_external_active_cross_cache", None)
        if cached is not None:
            return np.array(cached, copy=True)

        nvar_external = self.ugg.nvar_orb_external
        nvar_active = self.ugg.nvar_orb_active_active
        active_start = nvar_external
        active_stop = active_start + nvar_active
        real_active = getattr(self.ugg, "active_coordinates_real", False)
        active_dimension = nvar_active if real_active else 2 * nvar_active
        external_to_active = np.empty(
            (active_dimension, 2 * nvar_external), dtype=float,
        )
        unit = np.zeros(self.ugg.nvar_orb, dtype=np.complex128)
        for index in range(nvar_external):
            unit[index] = 1.0
            kappa = self.ugg.unpack_orb(unit)
            response = self._orbital_hessian_response_block(kappa)
            active_response = self.ugg.pack_orb(
                response / 2.0,
            )[active_start:active_stop]
            external_to_active[:nvar_active, index] = active_response.real
            if not real_active:
                external_to_active[nvar_active:, index] = active_response.imag

            unit[index] = 1.0j
            kappa = self.ugg.unpack_orb(unit)
            response = self._orbital_hessian_response_block(kappa)
            active_response = self.ugg.pack_orb(
                response / 2.0,
            )[active_start:active_stop]
            column = nvar_external + index
            external_to_active[:nvar_active, column] = active_response.real
            if not real_active:
                external_to_active[nvar_active:, column] = active_response.imag
            unit[index] = 0.0

        active_to_external = external_to_active.T
        self._Horb_external_active_cross_cache = np.array(
            active_to_external, copy=True,
        )
        return active_to_external

    def _apply_Horb_active_external_cross_reference(self, coordinates):
        """Apply the column-built AA-input/external-output reference."""
        coordinates = np.asarray(coordinates).reshape(-1)
        nvar_active = self.ugg.nvar_orb_active_active
        if coordinates.size != nvar_active:
            msg = (
                f"active-active vector has size {coordinates.size}; "
                f"expected {nvar_active}"
            )
            raise ValueError(msg)
        if getattr(self.ugg, "active_coordinates_real", False):
            if np.any(np.abs(coordinates.imag) > 1e-12):
                raise ValueError("active-active coordinates must be real-valued")
            real_coordinates = coordinates.real
        else:
            real_coordinates = np.concatenate((coordinates.real, coordinates.imag))
        response = self._get_Horb_external_active_cross() @ real_coordinates
        nvar_external = self.ugg.nvar_orb_external
        return response[:nvar_external] + 1.0j * response[nvar_external:]

    def _apply_Horb_active_external_cross(self, coordinates):
        """Apply the AA-input/external-output cross block directly.

        The validated forward map takes one block-MO external rotation to a
        projected active-active response.  This routine applies its adjoint
        to the supplied active coordinates without constructing that map one
        external column at a time.  The adjoint is taken with the doubled-real
        optimizer metric; it is not a complex conjugate transpose.

        All two-electron tensors retain bra-ket-bra-ket order.  An ERI block
        requested as (k1, k2, k3) therefore has fourth momentum
        k4 = kconserv[k1, k2, k3] and obeys
        k1 - k2 + k3 - k4 = G.  The three reverse contractions accumulate
        the response at k2, k3, and k4, respectively.
        """
        coordinates = np.asarray(coordinates).reshape(-1)
        rotation_map = self.ugg.active_active_map
        nvar_active = self.ugg.nvar_orb_active_active
        if coordinates.size != nvar_active:
            msg = (
                f"active-active vector has size {coordinates.size}; "
                f"expected {nvar_active}"
            )
            raise ValueError(msg)

        active = slice(self.ncore, self.nocc)
        dtype = np.result_type(
            coordinates.dtype, rotation_map.basis.dtype, self.fock1.dtype,
        )
        dual = np.zeros(
            (self.nkpts, self.nmo, self.nmo), dtype=dtype,
        )
        # Orbital Hessian responses are packed as kappa2/2.  Supplying half
        # the unpacked active direction is therefore the correct adjoint seed
        # for the full anti-Hermitian response matrix.
        dual[:, active, active] = rotation_map.unpack(coordinates) / 2.0
        if getattr(self.ugg, "active_coordinates_real", False):
            dual[:, active, active] *= np.sqrt(2.0)
        adjoint = np.zeros_like(dual)

        # Adjoint of the one-body and JK response.  The periodic Coulomb and
        # exchange map is self-adjoint in the uniform k-point trace metric, so
        # its reverse action is another call to the same spin-resolved map.
        potential_seed = np.empty(
            (2, self.nkpts, self.nmo, self.nmo), dtype=dtype,
        )
        dm1s_h = self.dm1s.conj().transpose(0, 1, 3, 2)
        for spin in range(2):
            seed = dual @ dm1s_h[spin]
            potential_seed[spin] = (
                seed + seed.conj().transpose(0, 2, 1)
            ) / 2.0
        veff_adjoint = self._get_veff_from_block_dm1s(potential_seed)

        for spin in range(2):
            density_seed = (
                self.h1s[spin].conj().transpose(0, 2, 1) @ dual
                + veff_adjoint[spin]
            )
            adjoint += density_seed @ dm1s_h[spin]
            adjoint -= dm1s_h[spin] @ density_seed

        fock1_h = self.fock1.conj().transpose(0, 2, 1)
        adjoint += (fock1_h @ dual - dual @ fock1_h) / 2.0

        fock1_one_body = sum(
            self.h1s[spin] @ self.dm1s[spin] for spin in range(2)
        )
        fock1_cumulant_h = (
            self.fock1 - fock1_one_body
        ).conj().transpose(0, 2, 1)
        adjoint -= fock1_cumulant_h @ dual

        kconserv = kpts_helper.get_kconserv(
            self.las._scf.cell, self.kpts,
        )
        cascm2_blocks = self._get_cascm2_kpts(kconserv)
        loop_log = lib.logger.new_logger(self.las)
        loop_t0 = (lib.logger.process_clock(), lib.logger.perf_counter())
        ppaa_path, papa_path, paap_path = self._get_response_einsum_paths("cross")
        for k1, k2, k3 in kpts_helper.loop_kkk(self.nkpts):
            k4 = kconserv[k1, k2, k3]
            cascm2_kpts = cascm2_blocks[k1, k2, k3]
            # Previous per-block transform, retained for reference:
            # cascm2_kpts = _get_casdm2_kpts(
            #     self.cascm2, self.mo_phase, (k1, k2, k3, k4),
            # )
            ppaa = self.eris.ppaa(k1, k2, k3)
            papa = self.eris.papa(k1, k2, k3)
            paap = self.eris.paap(k1, k2, k3)
            dual_active = dual[k1][:, active]

            # Adjoint of ppaa[p,x,s,t] kappa[k2,x,r] L[q,r,s,t].
            adjoint[k2][:, active] += np.einsum(
                "pq,pxst,qrst->xr",
                dual_active, ppaa.conj(), cascm2_kpts.conj(),
                optimize=ppaa_path,  # Previously optimize=True.
            )
            # Adjoint of -kappa[k3,s,x] papa[p,r,x,t] L[q,r,s,t].
            adjoint[k3][active, :] -= np.einsum(
                "pq,prxt,qrst->sx",
                dual_active, papa.conj(), cascm2_kpts.conj(),
                optimize=papa_path,  # Previously optimize=True.
            )
            # Adjoint of paap[p,r,s,x] kappa[k4,x,t] L[q,r,s,t].
            adjoint[k4][:, active] += np.einsum(
                "pq,prsx,qrst->xt",
                dual_active, paap.conj(), cascm2_kpts.conj(),
                optimize=paap_path,  # Previously optimize=True.
            )
        loop_log.timer("k-LASSCF active external cross loop", *loop_t0)

        response = adjoint - adjoint.conj().transpose(0, 2, 1)
        packed = np.asarray(self.ugg.pack_orb(response)).reshape(-1)
        nvar_external = self.ugg.nvar_orb_external
        return packed[:nvar_external]

    def _active_wannier_intermediates(self):
        """Return active-only Hessian intermediates in the Wannier basis."""
        cached = getattr(self, "_active_wannier_intermediates_cache", None)
        if cached is not None:
            return tuple(np.array(item, copy=True) for item in cached)

        rotation_map = self.ugg.active_active_map
        if not np.allclose(
                rotation_map.mo_phase, self.mo_phase,
                atol=1e-10, rtol=1e-10):
            raise ValueError(
                "UGG and Hessian operator use different Wannier/block maps"
            )

        coulomb = np.tensordot(
            self.casdm1s, self.eri_cas, axes=((1, 2), (2, 3)),
        )
        exchange = np.tensordot(
            self.casdm1s, self.eri_cas, axes=((1, 2), (2, 1)),
        )
        active_potential = coulomb + coulomb[::-1] - exchange

        # The block-MO potential sees the cell-averaged density. Remove that
        # mean field to recover the closed-core one-electron Hamiltonian.
        cellavgdm1s = _cell_average_dm1s(self.casdm1s, self.nkpts)
        coulomb_average = np.tensordot(
            cellavgdm1s, self.eri_cas, axes=((1, 2), (2, 3)),
        )
        exchange_average = np.tensordot(
            cellavgdm1s, self.eri_cas, axes=((1, 2), (2, 1)),
        )
        active_potential_average = (
            coulomb_average + coulomb_average[::-1] - exchange_average
        )

        active = slice(self.ncore, self.nocc)
        h1s_block_wannier = np.asarray([
            rotation_map.bloch_to_wannier(self.h1s[spin, :, active, active])
            for spin in range(2)
        ])
        # Remove the active mean field from the block Hamiltonian.  The
        # remaining closed-core one-electron term must be spin independent.
        block_h1 = h1s_block_wannier - active_potential_average
        h1_wannier = np.mean(block_h1, axis=0)
        _check_shape(
            h1_wannier, (self.ncastot, self.ncastot),
            label="h1_wannier",
        )
        h1s_average = h1_wannier[None] + active_potential_average
        if not np.allclose(
                h1s_average, h1s_block_wannier,
                atol=2e-8, rtol=2e-8):
            error = np.max(np.abs(h1s_average - h1s_block_wannier))
            raise ValueError(
                "Wannier active one-electron intermediates are spin "
                f"dependent; maximum error is {error:.3e}"
            )
        # Restore the full cell-dependent mean field for the Wannier response.
        h1s_wannier = h1_wannier[None] + active_potential
        fock1_wannier = sum(
            h1s_wannier[spin] @ self.casdm1s[spin].T
            for spin in range(2)
        )
        fock1_wannier += np.tensordot(
            self.eri_cas, self.cascm2,
            axes=((1, 2, 3), (1, 2, 3)),
        )
        self._active_wannier_intermediates_cache = (
            np.array(h1_wannier, copy=True),
            np.array(fock1_wannier, copy=True),
        )
        return h1_wannier, fock1_wannier

    def _active_wannier_response_intermediates(self):
        """Precontract the fixed densities with ERIs for repeated AA responses.

        Combine the mean-field products and cumulant into the density tensor
        entering the generalized Fock matrix. Contract the two unaffected ERI
        indices once, leaving two N^2-by-N^2 response matrices. Subsequent
        directions need matrix-vector products, without a four-index ERI
        derivative. Both kappa and its conjugate are retained explicitly.

        The matrices stay in memory when they and their construction workspace
        fit in max_memory. Otherwise they are built in row blocks and written
        to a temporary HDF5 file, and each matrix-vector product reads them
        back block by block.

        Returns
        -------
        tuple (base, direct, conjugate)
            Also stored as ``self._active_wannier_response_cache`` and reused
            until reset. With n = ``ncastot`` and ``effective`` the density
            tensor above (n, n, n, n):

            base : ndarray, shape (n, n)
                ``eri_cas`` contracted with ``effective`` over their last
                three indices; multiplies kappa^dagger from the left.
            direct : ndarray or h5py.Dataset, shape (n^2, n^2)
                Response matrix acting on ``kappa.reshape(-1)``.
            conjugate : ndarray or h5py.Dataset, shape (n^2, n^2)
                Response matrix acting on ``kappa.conj().reshape(-1)``.

            ``direct`` and ``conjugate`` are in-memory ndarrays when they
            fit in max_memory, otherwise datasets ("direct", "conjugate")
            in the temporary file ``self._active_wannier_response_file``.
            Both have the dtype of the ERIs and densities (complex for k-point
            data), and rows are indexed by the flattened output pair.
        """
        cached = getattr(self, "_active_wannier_response_cache", None)
        if cached is not None:
            return cached
        eri = self.eri_cas
        density = self.casdm1s.sum(axis=0)
        dtype = np.result_type(eri, self.cascm2, self.casdm1s)
        effective = np.array(self.cascm2, dtype=dtype, copy=True)
        effective += np.einsum("tq,rs->tqrs", density, density)
        effective -= np.einsum("xrq,xts->tqrs", self.casdm1s, self.casdm1s)
        n = self.ncastot
        base = np.tensordot(eri, effective, axes=((1, 2, 3), (1, 2, 3)))
        if self._response_cache_fits_in_memory():
            direct, conjugate = _response_matrix_blocks(eri, effective)
            direct = direct.reshape(n*n, n*n)
            conjugate = conjugate.reshape(n*n, n*n)
        else:
            self._close_active_wannier_response()
            self._active_wannier_response_file = lib.H5TmpFile()
            direct = self._active_wannier_response_file.create_dataset(
                "direct", shape=(n*n, n*n), dtype=dtype)
            conjugate = self._active_wannier_response_file.create_dataset(
                "conjugate", shape=(n*n, n*n), dtype=dtype)
            # Temporaries per block: two results and einsum intermediates.
            rows = max(1, min(n, int(
                0.4 * self._available_memory_bytes()
                // (4 * n**3 * np.dtype(dtype).itemsize))))
            for start in range(0, n, rows):
                stop = min(n, start + rows)
                block_direct, block_conjugate = _response_matrix_blocks(
                    eri[start:stop], effective)
                direct[start*n:stop*n] = block_direct.reshape(-1, n*n)
                conjugate[start*n:stop*n] = block_conjugate.reshape(-1, n*n)
            self._active_wannier_response_file.flush()
        self._active_wannier_response_cache = (base, direct, conjugate)
        return self._active_wannier_response_cache

    def _available_memory_bytes(self):
        max_memory = getattr(getattr(self, "las", None), "max_memory", None)
        if max_memory is None:
            max_memory = lib.param.MAX_MEMORY  # set by $PYSCF_MAX_MEMORY
        return max(0.0, max_memory - lib.current_memory()[0]) * 1e6

    def _response_cache_fits_in_memory(self):
        """Whether both response matrices and the build workspace fit in RAM."""
        itemsize = np.dtype(
            np.result_type(self.eri_cas, self.cascm2, self.casdm1s)
        ).itemsize
        return 6 * self.ncastot**4 * itemsize <= self._available_memory_bytes()

    def _apply_response_matrix(self, matrix, vector):
        """Return matrix @ vector, streaming row blocks when matrix is on disk."""
        if isinstance(matrix, np.ndarray):
            return matrix @ vector
        rows = max(1, int(min(256e6, 0.25 * self._available_memory_bytes())
                          // (matrix.shape[1] * matrix.dtype.itemsize)))
        out = np.empty(matrix.shape[0], dtype=np.result_type(matrix.dtype, vector))
        for start in range(0, matrix.shape[0], rows):
            stop = min(matrix.shape[0], start + rows)
            out[start:stop] = matrix[start:stop] @ vector
        return out

    def _orbital_hessian_response_active_active_wannier(self, kappa_wannier):
        """Apply the exact Wannier AA response using cached density contractions."""
        kappa = np.asarray(kappa_wannier)
        _check_shape(kappa, (self.ncastot, self.ncastot), label="kappa_wannier")
        h1, fock1 = self._active_wannier_intermediates()
        base, direct, conjugate = self._active_wannier_response_intermediates()
        h1_prime = h1 @ kappa - kappa @ h1
        fock_prime = h1_prime @ self.casdm1s.sum(axis=0).T
        fock_prime += kappa.conj().T @ base
        fock_prime += self._apply_response_matrix(
            direct, kappa.reshape(-1)).reshape(kappa.shape)
        fock_prime += self._apply_response_matrix(
            conjugate, kappa.conj().reshape(-1)).reshape(kappa.shape)
        gradient_prime = fock_prime - fock_prime.conj().T
        connection = (fock1 @ kappa - kappa @ fock1) / 2.0
        connection -= connection.conj().T
        return gradient_prime - connection

    def _orbital_hessian_response_active_active_wannier_slow(
            self, kappa_wannier):
        """Apply the analytic active-active Hessian in Wannier form.

        This is the active-only specialization of the molecular LASSCF OO
        response.  All RDMs and two-electron integrals remain in the complete
        Wannier active space.  The response includes the covariant
        half-commutator used by :meth:`_orbital_hessian_response`.
        """
        kappa_wannier = np.asarray(kappa_wannier)
        _check_shape(
            kappa_wannier, (self.ncastot, self.ncastot),
            label="kappa_wannier",
        )
        h1_wannier, fock1_wannier = (
            self._active_wannier_intermediates()
        )

        # Differentiate U^dagger h U and the four orbital coefficients of
        # (pq|rs) directly.  This is valid for a general complex
        # anti-Hermitian kappa and avoids real-orbital transpose shortcuts.
        h1_prime = (
            h1_wannier @ kappa_wannier
            - kappa_wannier @ h1_wannier
        )
        eri = self.eri_cas
        eri_prime = np.einsum(
            "ap,aqrs->pqrs", kappa_wannier.conj(), eri,
            optimize=True,
        )
        eri_prime += np.einsum(
            "bq,pbrs->pqrs", kappa_wannier, eri,
            optimize=True,
        )
        eri_prime += np.einsum(
            "cr,pqcs->pqrs", kappa_wannier.conj(), eri,
            optimize=True,
        )
        eri_prime += np.einsum(
            "ds,pqrd->pqrs", kappa_wannier, eri,
            optimize=True,
        )

        coulomb_prime = np.tensordot(
            self.casdm1s, eri_prime, axes=((1, 2), (2, 3)),
        )
        exchange_prime = np.tensordot(
            self.casdm1s, eri_prime, axes=((1, 2), (2, 1)),
        )
        h1s_prime = (
            h1_prime[None] + coulomb_prime + coulomb_prime[::-1]
            - exchange_prime
        )
        fock1_prime = sum(
            h1s_prime[spin] @ self.casdm1s[spin].T
            for spin in range(2)
        )
        fock1_prime += np.tensordot(
            eri_prime, self.cascm2,
            axes=((1, 2, 3), (1, 2, 3)),
        )

        gradient_prime = fock1_prime - fock1_prime.conj().T
        connection = (
            fock1_wannier @ kappa_wannier
            - kappa_wannier @ fock1_wannier
        ) / 2.0
        connection -= connection.conj().T
        return gradient_prime - connection

    def _apply_Horb_active_active(self, coordinates):
        """Apply the analytic Wannier AA Hessian in projected coordinates."""
        rotation_map = self.ugg.active_active_map
        coordinates = np.asarray(coordinates).reshape(-1)
        if coordinates.size != rotation_map.nvar:
            msg = (
                f"active-active vector has size {coordinates.size}; "
                f"expected {rotation_map.nvar}"
            )
            raise ValueError(msg)
        kappa_bloch = rotation_map.unpack(coordinates)
        kappa_wannier = rotation_map.bloch_to_wannier(kappa_bloch)
        response_wannier = (
            self._orbital_hessian_response_active_active_wannier(
                kappa_wannier,
            )
        )
        response_bloch = rotation_map.wannier_to_bloch(response_wannier)
        return rotation_map.pack(response_bloch / 2.0)

    def _make_orbital_response_dm(self, kappa):
        """Build one-sided 1-RDM and cumulant responses.

        odm1s is in the block-MO basis.  ocm2[k1,k2,k3] has three
        active indices at k1, k2, and k3 and one general orbital
        index at k4.  These are bra-ket-bra-ket tensor indices, so their
        momentum rule is k1 - k2 + k3 - k4 = G.
        """
        _check_shape(
            kappa, (self.nkpts, self.nmo, self.nmo), label="kappa",
        )
        odm1s = -np.einsum(
            "skpr,krq->skpq", self.dm1s, kappa, optimize=True,
        )

        kconserv = kpts_helper.get_kconserv(
            self.las._scf.cell, self.kpts,
        )
        active = slice(self.ncore, self.nocc)
        cascm2_blocks = self._get_cascm2_kpts(kconserv)
        dtype = np.result_type(self.cascm2.dtype, kappa.dtype)
        ocm2 = np.empty(
            (self.nkpts, self.nkpts, self.nkpts)
            + (self.ncas, self.ncas, self.ncas, self.nmo),
            dtype=dtype,
        )
        loop_log = lib.logger.new_logger(self.las)
        loop_t0 = (lib.logger.process_clock(), lib.logger.perf_counter())
        for k1, k2, k3 in kpts_helper.loop_kkk(self.nkpts):
            k4 = kconserv[k1, k2, k3]
            cascm2_kpts = cascm2_blocks[k1, k2, k3]
            # Previous per-block transform, retained for reference:
            # cascm2_kpts = _get_casdm2_kpts(
            #     self.cascm2, self.mo_phase, (k1, k2, k3, k4),
            # )
            ocm2[k1, k2, k3] = -np.einsum(
                "abcd,dp->abcp",
                cascm2_kpts, kappa[k4, active, :],
                optimize=True,
            )
        loop_log.timer("k-LASSCF orbital response cumulant contraction", *loop_t0)
        return odm1s, ocm2

    def _get_veff_response(self, odm1s):
        """Return spin-resolved JK response in the block-MO basis."""
        _check_shape(
            odm1s,
            (2, self.nkpts, self.nmo, self.nmo),
            label="odm1s",
        )
        # odm1s = -D kappa is the ket-side response.  Because D is Hermitian
        # and kappa is anti-Hermitian, its bra-side partner is
        # (-D kappa)^dagger = kappa D.  Thus this adjoint is the actual
        # first-order Hermitian density, not a real-orbital transpose shortcut.
        dm1s_mo = odm1s + odm1s.conj().transpose(0, 1, 3, 2)
        return self._get_veff_from_block_dm1s(dm1s_mo)

    def _get_ci_veff_response(self, tdm1s_block):
        """Return JK response to a full Hermitian CI transition density.

        tdm1s_block is already Hermitian and must not be completed a
        second time.  This helper is normalization neutral: it returns the
        response to exactly the density supplied by its caller.
        """
        _check_shape(
            tdm1s_block,
            (2, self.nkpts, self.nmo, self.nmo),
            label="transition_dm1s_block",
        )
        return self._get_veff_from_block_dm1s(tdm1s_block)

    def _get_veff_from_block_dm1s(self, dm1s_mo):
        """Transform a Hermitian block-MO density through the AO JK map."""
        dm1s_mo = np.asarray(dm1s_mo)
        _check_shape(
            dm1s_mo,
            (2, self.nkpts, self.nmo, self.nmo),
            label="dm1s_mo_response",
        )
        dtype = np.result_type(dm1s_mo.dtype, self.mo_coeff.dtype)
        dm1s_ao = np.empty(
            (2, self.nkpts, self.nao, self.nao), dtype=dtype,
        )
        for k in range(self.nkpts):
            mo_coeff = self.mo_coeff[k]
            dm1s_ao[:, k] = (
                mo_coeff @ dm1s_mo[:, k] @ mo_coeff.conj().T
            )

        veff_ao = np.asarray(self.las.get_veff(
            self.las._scf.cell, dm_kpts=dm1s_ao,
            hermi=1, kpts=self.kpts,
        ))
        _check_shape(
            veff_ao,
            (2, self.nkpts, self.nao, self.nao),
            label="veff_prime_ao",
        )
        veff_mo = np.empty(
            (2, self.nkpts, self.nmo, self.nmo),
            dtype=np.result_type(veff_ao.dtype, self.mo_coeff.dtype),
        )
        for k in range(self.nkpts):
            mo_coeff = self.mo_coeff[k]
            veff_mo[:, k] = (
                mo_coeff.conj().T @ veff_ao[:, k] @ mo_coeff
            )
        return veff_mo

    def _symmetrize_active_ocm2(self, ocm2):
        """Complete the active cumulant response using its two symmetries.

        For bra-ket-bra-ket ordering, Hermiticity is
        L[a,b,c,d] = L[b,a,d,c].conj() and electron-pair exchange is
        L[a,b,c,d] = L[c,d,a,b].  The corresponding source k-point blocks
        are (k2,k1,k4) and (k3,k4,k1); each still obeys the original
        + - + - momentum rule.
        """
        _check_shape(
            ocm2,
            (self.nkpts, self.nkpts, self.nkpts,
             self.ncas, self.ncas, self.ncas, self.nmo),
            label="ocm2",
        )
        active = slice(self.ncore, self.nocc)
        one_sided = ocm2[..., active]
        half = np.empty_like(one_sided)
        result = np.empty_like(one_sided)
        kconserv = kpts_helper.get_kconserv(
            self.las._scf.cell, self.kpts,
        )

        for k1, k2, k3 in kpts_helper.loop_kkk(self.nkpts):
            k4 = kconserv[k1, k2, k3]
            half[k1, k2, k3] = (
                one_sided[k1, k2, k3]
                + one_sided[k2, k1, k4].conj().transpose(1, 0, 3, 2)
            )
        for k1, k2, k3 in kpts_helper.loop_kkk(self.nkpts):
            k4 = kconserv[k1, k2, k3]
            result[k1, k2, k3] = (
                half[k1, k2, k3]
                + half[k3, k4, k1].transpose(2, 3, 0, 1)
            )
        return result

    def orbital_response(self, kappa, odm1s, ocm2, veff_prime):
        """Build the complex block-MO orbital Hessian response."""
        _check_shape(
            kappa, (self.nkpts, self.nmo, self.nmo), label="kappa",
        )
        _check_shape(
            odm1s, (2, self.nkpts, self.nmo, self.nmo), label="odm1s",
        )
        _check_shape(
            veff_prime,
            (2, self.nkpts, self.nmo, self.nmo),
            label="veff_prime",
        )
        edm1s = odm1s + odm1s.conj().transpose(0, 1, 3, 2)
        ecm2 = self._symmetrize_active_ocm2(ocm2)
        dtype = np.result_type(
            edm1s.dtype, ecm2.dtype, veff_prime.dtype, self.fock1.dtype,
        )
        f1_prime = np.zeros(
            (self.nkpts, self.nmo, self.nmo), dtype=dtype,
        )
        fock1_one_body = np.zeros_like(f1_prime)
        active = slice(self.ncore, self.nocc)

        for k in range(self.nkpts):
            for spin in range(2):
                fock1_one_body[k] += (
                    self.h1s[spin, k] @ self.dm1s[spin, k]
                )
                f1_prime[k] += self.h1s[spin, k] @ edm1s[spin, k]
                f1_prime[k] += veff_prime[spin, k] @ self.dm1s[spin, k]
            f1_prime[k] += (
                self.fock1[k] @ kappa[k]
                - kappa[k] @ self.fock1[k]
            ) / 2.0

        for k1, k2, k3 in kpts_helper.loop_kkk(self.nkpts):
            paaa = self.eri_paaa(k1, k2, k3)
            f1_prime[k1][:, active] += np.tensordot(
                paaa, ecm2[k1, k2, k3],
                axes=((1, 2, 3), (1, 2, 3)),
            )

        f1_prime += self._orbital_response_external_cumulant(
            kappa, self.fock1 - fock1_one_body,
        )
        return f1_prime - f1_prime.conj().transpose(0, 2, 1)

    def _orbital_response_external_cumulant(
            self, kappa, fock1_cumulant):
        """Differentiate the cumulant Fock term for external rotations.

        The molecular real-orbital implementation reduces all four integral
        derivatives to ppaa and papa by permutational symmetry.  For
        complex Bloch orbitals, some of those permutations also conjugate the
        integrals.  Contracting the three differentiated active integral
        indices directly with the disk-backed ppaa, papa, and
        paap blocks avoids that real-only assumption.

        The returned matrix omits the final skew-Hermitian completion.  Its
        -F_cumulant @ kappa connection term combines with the half
        commutator already added by :meth:`orbital_response` to give the
        covariant orbital Hessian used by the molecular implementation.

        This is the first-order expansion of mc1step.gorb_update.  The
        stored ERIs retain bra-ket-bra-ket order and therefore always use
        k1 - k2 + k3 - k4 = G.  mc1step also constructs a regrouped
        hdm2_ppaa[p,u,q,v] tensor whose labels obey k1 + k2 - k3 - k4;
        that alternate rule does not apply here because the contractions below
        consume kappa before such a regrouped Hessian tensor is formed.
        """
        _check_shape(
            kappa, (self.nkpts, self.nmo, self.nmo), label="kappa",
        )
        _check_shape(
            fock1_cumulant,
            (self.nkpts, self.nmo, self.nmo),
            label="fock1_cumulant",
        )
        active = slice(self.ncore, self.nocc)
        kappa_external = np.array(kappa, copy=True)
        kappa_external[:, active, active] = 0
        response = -np.einsum(
            "kpr,krq->kpq", fock1_cumulant, kappa_external,
            optimize=True,
        )
        kconserv = kpts_helper.get_kconserv(
            self.las._scf.cell, self.kpts,
        )

        cascm2_blocks = self._get_cascm2_kpts(kconserv)
        loop_log = lib.logger.new_logger(self.las)
        loop_t0 = (lib.logger.process_clock(), lib.logger.perf_counter())
        ppaa_path, papa_path, paap_path = self._get_response_einsum_paths("cumulant")
        for k1, k2, k3 in kpts_helper.loop_kkk(self.nkpts):
            k4 = kconserv[k1, k2, k3]
            cascm2_kpts = cascm2_blocks[k1, k2, k3]
            # Previous per-block transform, retained for reference:
            # cascm2_kpts = _get_casdm2_kpts(
            #     self.cascm2, self.mo_phase, (k1, k2, k3, k4),
            # )
            ppaa = self.eris.ppaa(k1, k2, k3)
            papa = self.eris.papa(k1, k2, k3)
            paap = self.eris.paap(k1, k2, k3)
            # Ket index 2 of ppaa: dU/dt = kappa.
            response[k1][:, active] += np.einsum(
                "pxst,xr,qrst->pq",
                ppaa, kappa_external[k2, :, active], cascm2_kpts,
                optimize=ppaa_path,  # Previously optimize=True.
            )
            # Bra index 3 of papa: d(U*)/dt = kappa*; using
            # kappa*_{x,s} = -kappa_{s,x} gives the explicit minus sign.
            response[k1][:, active] -= np.einsum(
                "sx,prxt,qrst->pq",
                kappa_external[k3, active, :], papa, cascm2_kpts,
                optimize=papa_path,  # Previously optimize=True.
            )
            # Ket index 4 of paap: dU/dt = kappa.
            response[k1][:, active] += np.einsum(
                "prsx,xt,qrst->pq",
                paap, kappa_external[k4, :, active], cascm2_kpts,
                optimize=paap_path,  # Previously optimize=True.
            )
        loop_log.timer("k-LASSCF external cumulant loop", *loop_t0)
        return response

    def _zero_ci_step(self, dtype):
        """Return zero determinant vectors with the reference CI layout."""
        return [
            [
                np.zeros_like(c0, dtype=np.result_type(c0, dtype))
                for c0 in ci0_r
            ]
            for ci0_r in self.ci
        ]

    @staticmethod
    def _ci_step_is_zero(ci1):
        """Return whether every determinant coefficient in ci1 is zero."""
        return not any(np.any(c1) for ci1_r in ci1 for c1 in ci1_r)

    def _matvec(self, x):
        """Dispatch a combined packed orbital/CI Hessian-vector product.

        The UGG owns the external vector layout.  The existing CI-CI action
        is evaluated only for a nonzero CI component.  A nonzero orbital
        component is routed to both the orbital-orbital and CI-output/orbital-
        input responses, after which the reciprocal orbital-output/CI-input
        and CI-CI responses are added when needed.
        """
        kappa1, ci1 = self.ugg.unpack(x)
        dtype = np.result_type(np.asarray(x).dtype, kappa1.dtype)

        debug_zero_response = (
            getattr(getattr(self, "las", None), "verbose", 0)
            >= lib.logger.DEBUG1
        )
        if np.any(kappa1) or debug_zero_response:
            kappa2 = np.asarray(self._orbital_hessian_response(kappa1))
            _check_shape(kappa2, np.shape(kappa1), label="kappa2")
            ci2 = self._ci_orbital_hessian_response(kappa1)
        else:
            kappa2 = np.zeros_like(kappa1, dtype=dtype)
            ci2 = self._zero_ci_step(dtype)

        if not self._ci_step_is_zero(ci1) or debug_zero_response:
            tdm1rs, tcm2 = self.make_tdm1s2c_sub(ci1)
            tdm1s_block = self._transition_dm1s_to_block(tdm1rs)
            veff_ci = self._get_ci_veff_response(tdm1s_block)
            kappa2 = kappa2 + self._orbital_ci_hessian_response(
                tdm1rs, tcm2, tdm1s_block=tdm1s_block,
                veff_ci=veff_ci,
            )
            h1frs_response = self.get_h1eff_response(
                tdm1rs, tdm1s_block=tdm1s_block,
                veff_block=veff_ci,
            )
            ci2_ci = self._ci_hessian_response(
                ci1, tdm1rs=tdm1rs,
                h1frs_response=h1frs_response,
            )
            ci2 = [
                [
                    orbital_response + ci_response
                    for orbital_response, ci_response in zip(
                        orbital_response_r, ci_response_r,
                    )
                ]
                for orbital_response_r, ci_response_r in zip(ci2, ci2_ci)
            ]

        kappa2 = kappa2 + self.level_shift * kappa1
        ci2 = [
            [
                response + self.level_shift * trial
                for response, trial in zip(response_r, trial_r)
            ]
            for response_r, trial_r in zip(ci2, ci1)
        ]

        return self.ugg.pack(kappa2 / 2.0, ci2)

    _rmatvec = _matvec


def get_hop(klas, mo_coeff=None, ci=None, ugg=None, **kwargs):
    """Build the periodic orbital/CI Hessian at the current keyframe."""
    if mo_coeff is None:
        mo_coeff = klas.mo_coeff
    if ci is None:
        ci = klas.ci
    if ugg is None:
        ugg = klas.get_ugg(mo_coeff=mo_coeff, ci=ci)
    hop = getattr(klas, "_hop", KLASSCF_HessianOperator)
    return hop(klas, ugg, mo_coeff=mo_coeff, ci=ci, **kwargs)


def _optimizer_metric(klas, ugg):
    """Return the metric for the supported single-state optimizer."""
    weights = np.asarray(klas.weights, dtype=float).reshape(-1)
    if weights.size != int(klas.nroots):
        raise ValueError(
            f"weights has size {weights.size}; expected {klas.nroots}"
        )
    if weights.size != 1 or not np.allclose(weights, 1.0):
        raise NotImplementedError(
            "state-averaged k-LASSCF needs the CI weights in the real "
            "optimizer metric"
        )
    return np.ones(ugg.nvar_tot, dtype=float)


# The functions below use full active-space tensors unless the klas object
# defines a method of the same purpose (see klasscf_transsym).

def _get_optimizer_eris(klas, mo_coeff):
    """Active-space integrals carried between macroiterations."""
    hook = getattr(klas, "_get_optimizer_eris", None)
    if hook is not None:
        return hook(mo_coeff)
    return klas.get_h2cas(mo_coeff)


def _make_keyframe_densities(klas, mo_coeff, ci):
    """Build CI/AO densities and the periodic effective potential."""
    hook = getattr(klas, "_make_keyframe_densities", None)
    if hook is not None:
        return hook(mo_coeff, ci)
    casdm1frs = klas.states_make_casdm1s_sub(ci=ci)
    casdm1s_sub = klas.make_casdm1s_sub(
        ci=ci, casdm1frs=casdm1frs,
    )
    dm1s_kpts = klas.make_rdm1s(
        mo_coeff=mo_coeff, ci=ci, casdm1s_sub=casdm1s_sub,
    )
    veff_kpts = klas.get_veff(
        klas._scf.cell, dm_kpts=dm1s_kpts,
    )
    return casdm1frs, casdm1s_sub, dm1s_kpts, veff_kpts


def ci_cycle(
        klas, mo_coeff, ci0, veff_kpts, h2eff, casdm1frs, log):
    """Solve every local CI problem once in the current LAS environment.

    Each fragment Hamiltonian is built from the densities at the start of
    the keyframe, and each unfrozen ``fcibox`` is diagonalized exactly once.
    This is the synchronous LASSCF CI refresh, not the outer product-state
    fixed-point solver used by standalone k-LASCI.
    """
    hook = getattr(klas, "_ci_cycle", None)
    if hook is not None:
        return hook(mo_coeff, ci0, veff_kpts, h2eff, casdm1frs, log)
    h1eff = klas.h1e_for_las(
        mo_coeff=mo_coeff,
        ci=ci0,
        veff=veff_kpts,
        eri_cas=h2eff,
        casdm1frs=casdm1frs,
    )
    frozen_ci = set(getattr(klas, "frozen_ci", None) or [])
    e_sub = []
    ci1 = []
    offset = 0
    for ifrag, (fcibox, norb, nelec, h1e, c0) in enumerate(zip(
            klas.fciboxes, klas.ncas_sub, klas.nelecas_sub, h1eff, ci0)):
        stop = offset + int(norb)
        h2frag = h2eff[
            offset:stop, offset:stop, offset:stop, offset:stop
        ]
        if ifrag in frozen_ci:
            energy = 0.0
            c1 = c0
        else:
            max_memory = max(
                400, klas.max_memory - lib.current_memory()[0],
            )
            energy, c1 = fcibox.kernel(
                h1e, h2frag, norb, nelec,
                ci0=c0, verbose=log, max_memory=max_memory,
            )
        e_sub.append(energy)
        ci1.append(c1)
        offset = stop
    return e_sub, ci1


def _fixed_ci_energies(klas, mo_coeff, ci, h2eff):
    """Evaluate root energies without optimizing the product-state CI."""
    hook = getattr(klas, "_fixed_ci_energies", None)
    if hook is not None:
        return hook(mo_coeff, ci, h2eff)
    h1eff, energy_core = klas.h1e_for_cas(
        mo_coeff=mo_coeff, ncas=klas.ncas, ncore=klas.ncore,
    )
    dtype = np.result_type(h1eff, h2eff, energy_core)
    e_cas = np.empty(klas.nroots, dtype=dtype)
    e_states = np.empty(klas.nroots, dtype=dtype)
    for iroot in range(klas.nroots):
        fcisolvers = [box.fcisolvers[iroot] for box in klas.fciboxes]
        solver = ImpureProductStateFCISolver(
            fcisolvers,
            lweights=[[1.0] for _ in fcisolvers],
            stdout=klas.stdout,
            verbose=lib.logger.QUIET,
        )
        energy_active = solver.energy_elec(
            h1eff, h2eff, [roots[iroot] for roots in ci],
            klas.ncas_sub, klas.nelecas_sub, ecore=0,
        )
        e_cas[iroot] = energy_active / klas.nkpts
        e_states[iroot] = (energy_active + energy_core) / klas.nkpts
    e_tot = np.dot(klas.weights, e_states)
    e_lexc = [
        [np.zeros(1, dtype=dtype) for _ in range(klas.nroots)]
        for _ in range(klas.nfrags)
    ]
    return e_tot, e_states, e_cas, e_lexc


def _get_mo_energy(hop):
    """Return diagonal state-averaged Fock values for each k-point."""
    h1s = getattr(hop, "h1s", None)
    if h1s is None:
        return None
    fock = np.asarray(h1s).sum(axis=0) / 2.0
    return np.diagonal(fock, axis1=-2, axis2=-1).real.copy()


def _micro_diagonal(hop, metric):
    """Build a positive approximate diagonal in the solver's real coordinates.

    The stored CI diagonal describes H, while the CI energy Hessian uses
    2*(H-E).  Real and imaginary external orbital coordinates share an
    approximate diagonal; active-active coordinates have separate analytic
    diagonals. Absolute values make the preconditioner positive for MINRES.
    A UGG with an imaginary_mask returns a compact nvar_real-length diagonal;
    adapters without a compact layout retain their doubled-real diagonal.
    """
    get_diagonal = getattr(hop, "_get_Hdiag", None)
    if get_diagonal is None:
        return None
    diagonal = np.asarray(get_diagonal()).real.copy()
    _check_shape(diagonal, metric.shape, label="micro Hessian diagonal")
    norb = hop.ugg.nvar_orb
    offset = norb
    for ifrag, transformers in enumerate(hop.ci_transformers):
        if ifrag in hop.frozen_ci:
            continue
        for iroot, transformer in enumerate(transformers):
            stop = offset + transformer.ncsf
            diagonal[offset:stop] = 2 * (
                diagonal[offset:stop] - np.real(hop.e0[ifrag][iroot])
            )
            offset = stop
    if offset != diagonal.size:
        raise ValueError("CI diagonal does not match the optimizer layout")
    imaginary = diagonal.copy()
    nactive = getattr(hop.ugg, "nvar_orb_active_active", 0)
    if nactive and not getattr(hop.ugg, "active_coordinates_real", False):
        hessian, conjugate_hessian = hop._get_Horb_active_active()
        imaginary[norb - nactive:norb] = np.diag(
            hessian - conjugate_hessian,
        ).real
    diagonal[:norb] += hop.level_shift / 2
    imaginary[:norb] += hop.level_shift / 2
    diagonal[norb:] += hop.level_shift
    imaginary[norb:] += hop.level_shift
    diagonal = np.concatenate((metric * diagonal, metric * imaginary))
    if hasattr(hop.ugg, "imaginary_mask"):
        # Remove inactive slots before validation and flooring. They must not
        # affect the compact preconditioner or its numerical scale.
        mask = np.concatenate((np.ones(hop.ugg.nvar_tot, dtype=bool),
                               hop.ugg.imaginary_mask))
        diagonal = diagonal[mask]
    if not np.all(np.isfinite(diagonal)):
        raise ValueError("micro Hessian diagonal must be finite")
    floor = max(1e-8, 1e-4 * np.max(np.abs(diagonal), initial=0.0))
    return np.maximum(np.abs(diagonal), floor)


def _micro_initial_guess(gradient, diagonal, trust_radius, ugg=None):
    """Return -D^-1 g in the UGG layout, shifted to fit the trust radius."""
    if diagonal is None:
        return None, None, 0.0
    to_real = getattr(ugg, "to_real", SolveScipyMINRESForCplx.unpack_complex)
    from_real = getattr(ugg, "from_real", SolveScipyMINRESForCplx.pack_real)
    real_gradient = to_real(gradient)
    shift = 0.0
    if np.linalg.norm(real_gradient / diagonal) > trust_radius:
        lower = 0.0
        upper = np.linalg.norm(real_gradient) / trust_radius
        for _ in range(60):
            midpoint = (lower + upper) / 2
            norm = np.linalg.norm(real_gradient / (diagonal + midpoint))
            if norm > trust_radius:
                lower = midpoint
            else:
                upper = midpoint
        shift = upper
    diagonal = diagonal + shift
    guess = from_real(-real_gradient / diagonal)
    return _limit_micro_step(guess, trust_radius), diagonal, float(shift)


def _limit_micro_step(step, trust_radius):
    """Bound the step norm and its largest complex coordinate."""
    norm = np.linalg.norm(step)
    largest = np.max(np.abs(step), initial=0.0)
    scale = min(
        1.0, trust_radius / max(norm, 1e-30),
        (np.pi / 2) / max(largest, 1e-30),
    )
    return np.asarray(step) * scale


class _MicroIterationInstability(RuntimeError):
    """Signal that a Krylov iterate or residual became nonfinite."""


class _MicroIterationConverged(RuntimeError):
    """Stop the iterative solver once its measured residual is small."""


def _micro_hessian_action(step, basis, hessian_basis, matvec):
    """Reuse stored real Krylov actions when the step lies in their span."""
    if basis:
        q = np.column_stack(basis)
        coefficients = np.real(q.conj().T @ step)
        remainder = step - q @ coefficients
        if np.linalg.norm(remainder) <= 1e-12 * max(np.linalg.norm(step), 1e-30):
            return np.column_stack(hessian_basis) @ coefficients
    return np.asarray(matvec(step))


def _regularize_micro_step(step, gradient, basis, hessian_basis,
                           trust_radius, level_shift):
    """Regularize the Hessian in the real Krylov subspace already sampled.

    Complex vectors store two real coordinates.  Real inner products are
    therefore required here, including during orthogonalization in kernel.
    A shifted projected solve handles negative or nearly zero curvature;
    its shift also enforces the trust radius without extra Hessian actions.
    """
    if not basis:
        return step, 0.0, None
    q = np.column_stack(basis)
    hq = np.column_stack(hessian_basis)
    projected = np.real(q.conj().T @ hq)
    eigenvalues, eigenvectors = linalg.eigh((projected + projected.T) / 2)
    # Bound the condition number of the shifted projected Hessian to
    # approximately 1e4, rather than just moving negative modes above zero.
    curvature_floor = max(
        float(level_shift),
        1e-4 * np.max(np.abs(eigenvalues)),
        1e-12,
    )
    shift = max(0.0, curvature_floor - eigenvalues[0])
    slope = np.real(np.vdot(gradient, step))
    if shift == 0.0 and slope < 0.0 and np.linalg.norm(step) <= trust_radius:
        return step, 0.0, float(eigenvalues[0])

    rhs = eigenvectors.T @ np.real(q.conj().T @ gradient)

    def coefficients(value):
        return -rhs / (eigenvalues + value)

    if np.linalg.norm(coefficients(shift)) > trust_radius:
        lower = shift
        upper = max(shift, np.linalg.norm(rhs) / trust_radius - eigenvalues[0])
        for _ in range(60):
            midpoint = (lower + upper) / 2
            if np.linalg.norm(coefficients(midpoint)) > trust_radius:
                lower = midpoint
            else:
                upper = midpoint
        shift = upper
    step = q @ (eigenvectors @ coefficients(shift))
    return step, float(shift), float(eigenvalues[0])


def _backtrack_macro_step(klas, hop, step, gradient, h2eff, energy,
                         trust_radius, max_backtracks, log):
    """Accept a decrease in actual energy, or keep the current keyframe.

    Every trial retracts from the same orbitals/CI and rebuilds its active
    integrals. If the Newton direction fails, try a bounded negative gradient.
    Gradients use the supercell energy, whereas acceptance uses energy/cell.
    """
    energy = float(np.real(energy))
    directions = (step, _limit_micro_step(-gradient, trust_radius))
    for idir, direction in enumerate(directions):
        if idir:
            log.info("Backtracking k-LASSCF negative-gradient fallback")
        slope = float(np.real(np.vdot(gradient, direction))) / klas.nkpts
        if slope >= 0.0 or not np.isfinite(slope):
            continue
        for backtrack in range(max_backtracks + 1):
            scale = 0.5 ** backtrack
            mo_trial, ci_trial, h2_trial = hop.update_mo_ci_eri(
                scale * direction, h2eff,
            )
            energies = _fixed_ci_energies(klas, mo_trial, ci_trial, h2_trial)
            trial_energy = float(np.real(energies[0]))
            if (np.isfinite(energies[0]) and trial_energy <=
                    energy + 1e-4 * scale * slope + _ENERGY_COMPARISON_TOL):
                log.debug(
                    "Accepted k-LASSCF trial: E = %.15g ; dE = %.6g ; "
                    "scale = %.6g", trial_energy, trial_energy - energy, scale,
                )
                if backtrack:
                    log.debug("Accepted k-LASSCF step scaled by %.6g", scale)
                return mo_trial, ci_trial, h2_trial, energies
            log.debug(
                "Rejected k-LASSCF trial: E = %.15g ; keyframe E = %.15g ; "
                "scale = %.6g", trial_energy, energy, scale,
            )
    return None


def kernel(
        klas, mo_coeff=None, ci0=None, conv_tol_grad=None, verbose=None,
        conv_tol=None):
    """Run the k-LASSCF macro/micro optimization.

    Convergence requires both orbital/CI gradient norms below conv_tol_grad
    and an absolute energy change below conv_tol (Hartree per primitive cell)
    between consecutive macro keyframes, including their local CI refreshes.
    The initial keyframe has no previous energy and cannot satisfy this test.

    Each macroiteration refreshes the local CI vectors and constructs a new
    orbital/CI Hessian keyframe.  MINRES samples the Newton equation in doubled
    real coordinates for at most ``max_cycle_micro`` iterations, increasing
    to ``max_cycle_micro_near_convergence`` when the largest gradient norm
    is below ten times its convergence tolerance. The measured linear
    residual controls early stopping; growth relative to the first iterate
    does not abort a solve. Negative or small curvature in that Krylov
    subspace is regularized before restricting
    the step to the trust region and retracting it into new orbitals and
    normalized CI vectors before the next keyframe.  A positive diagonal
    preconditioner supplies the initial guess, with a floating shift for a
    large guess and recovery of a bounded step if the microiteration diverges.
    Actual-energy backtracking rejects uphill orbital/CI updates and falls
    back to a negative-gradient direction. Failed trials retain the keyframe.

    State-averaged optimization is intentionally disabled until its CI weights
    are incorporated in the real optimizer metric.
    """
    if mo_coeff is None:
        mo_coeff = klas.mo_coeff
    else:
        mo_coeff = np.asarray(mo_coeff)
    ci = klas.ci if ci0 is None else ci0
    if conv_tol_grad is None:
        conv_tol_grad = klas.conv_tol_grad
    if verbose is None:
        verbose = klas.verbose

    if conv_tol is None:
        conv_tol = klas.conv_tol
    conv_tol = float(conv_tol)
    conv_tol_grad = float(conv_tol_grad)
    micro_rtol_max = float(getattr(klas, "micro_rtol_max", 1e-3))
    max_macro = int(klas.max_cycle_macro)
    max_micro = int(klas.max_cycle_micro)
    max_micro_near = int(getattr(klas, "max_cycle_micro_near_convergence", 20))
    min_macro = int(klas.min_cycle_macro)
    trust_radius = float(klas.trust_radius)
    max_backtracks = int(getattr(klas, "max_step_backtracks", 8))

    log = lib.logger.new_logger(klas, verbose)
    log.debug("Start k-LASSCF")
    log.info("k-LASSCF convergence tolerances and optimizer settings:")
    log.info("conv_tol = %g Ha/cell", conv_tol)
    log.info("conv_tol_grad = %g", conv_tol_grad)
    log.info("max_cycle_macro = %d", max_macro)
    log.info("max_cycle_micro = %d", max_micro)
    log.info("max_cycle_micro_near_convergence = %d", max_micro_near)
    log.info("near-convergence gradient threshold = %g", 10 * conv_tol_grad)
    log.info("micro_rtol_max = %g", micro_rtol_max)
    log.info("trust_radius = %g", trust_radius)
    log.info("ah_level_shift = %g", float(getattr(klas, "ah_level_shift", 1e-8)))
    log.info("max_step_backtracks = %d", max_backtracks)
    log.info("")
    t0 = (lib.logger.process_clock(), lib.logger.perf_counter())
    # Per-step wall-time bookkeeping for the timing summary at the end.
    tlap = t0
    step_times = {}

    def lap(label):
        nonlocal tlap
        tnew = log.timer(f"k-LASSCF {label}", *tlap)
        cpu, wall = step_times.get(label, (0.0, 0.0))
        step_times[label] = (cpu + tnew[0] - tlap[0], wall + tnew[1] - tlap[1])
        tlap = tnew

    def report_total(label, cpu, wall):
        # Replay an accumulated (cpu, wall) total through log.timer.
        log.timer(label, lib.logger.process_clock() - cpu,
                  lib.logger.perf_counter() - wall)

    # Wall time of each macroiteration, and of the Hessian matvecs.
    macro_times = []
    macro_t0 = None
    hess_stats = {"n": 0, "cpu": 0.0, "wall": 0.0}

    def end_macro():
        nonlocal macro_t0
        if macro_t0 is not None:
            tnow = log.timer(
                f"k-LASSCF macro iter {len(macro_times)}", *macro_t0)
            macro_times.append((tnow[0] - macro_t0[0], tnow[1] - macro_t0[1]))
            macro_t0 = None

    converged = False
    final_hop = None
    e_tot = e_states = e_cas = e_lexc = None
    norm_gorb = norm_gci = 0.0
    accepted_energies = None
    previous_macro_energy = None
    total_microiterations = 0

    h2eff = _get_optimizer_eris(klas, mo_coeff)
    lap("initial get_h2cas")
    if ci is None or any(
            roots is None or any(c is None for c in roots) for roots in ci):
        ci = klas.get_init_guess_ci(
            mo_coeff, ci0=ci, eri_cas=h2eff,
        )
    if ci is None or any(
            roots is None or any(c is None for c in roots) for roots in ci):
        raise RuntimeError("failed to populate the initial CI vectors")
    lap("initial CI guess")
    (
        casdm1frs, casdm1s_sub, dm1s_kpts, veff_kpts,
    ) = _make_keyframe_densities(klas, mo_coeff, ci)
    lap("keyframe densities")

    # The extra keyframe evaluates the gradient after the final allowed step.
    for imacro in range(max_macro + 1):
        end_macro()
        macro_t0 = (lib.logger.process_clock(), lib.logger.perf_counter())
        hess_n0 = hess_stats["n"]
        hess_t0 = (hess_stats["cpu"], hess_stats["wall"])
        ci_before_refresh = [
            [np.array(c, copy=True) for c in roots] for roots in ci
        ]
        densities_before_refresh = (
            casdm1frs, casdm1s_sub, dm1s_kpts, veff_kpts,
        )
        e_sub, ci = ci_cycle(
            klas, mo_coeff, ci, veff_kpts, h2eff, casdm1frs, log,
        )
        log.info("k-LASSCF subspace CI energies: %s", e_sub)
        lap("CI cycle")
        (
            casdm1frs, casdm1s_sub, dm1s_kpts, veff_kpts,
        ) = _make_keyframe_densities(klas, mo_coeff, ci)
        lap("keyframe densities")
        e_tot, e_states, e_cas, e_lexc = _fixed_ci_energies(
            klas, mo_coeff, ci, h2eff,
        )
        lap("fixed-CI energies")
        # Simultaneously refreshing all local CI problems is not guaranteed
        # to decrease the product-state energy. Preserve the accepted trial
        # if that synchronous refresh goes uphill or becomes nonfinite.
        if accepted_energies is not None:
            previous_energy = float(np.real(accepted_energies[0]))
            if (not np.isfinite(e_tot) or np.real(e_tot) >
                    previous_energy + _ENERGY_COMPARISON_TOL):
                log.info("Rejected uphill k-LASSCF synchronous CI refresh")
                ci = ci_before_refresh
                (casdm1frs, casdm1s_sub, dm1s_kpts,
                 veff_kpts) = densities_before_refresh
                e_tot, e_states, e_cas, e_lexc = accepted_energies

        # The active-active rotation map depends on the current Wannier
        # transformation, so optimizer coordinates are rebuilt per keyframe.
        ugg = klas.get_ugg(mo_coeff=mo_coeff, ci=ci)
        metric = _optimizer_metric(klas, ugg)
        lap("get_ugg + metric")
        # Free the integrals of the previous keyframe before building new ones.
        final_hop = None
        final_hop = klas.get_hop(
            mo_coeff=mo_coeff, ci=ci, ugg=ugg,
            casdm1frs=casdm1frs, h2eff=h2eff,
            veff_kpts=veff_kpts, dm1s_kpts=dm1s_kpts,
        )
        lap("get_hop (ERIs + Hessian setup)")
        gradient = np.asarray(final_hop.get_grad()).reshape(-1)
        if gradient.size != ugg.nvar_tot:
            raise ValueError(
                f"gradient has size {gradient.size}; expected {ugg.nvar_tot}"
            )

        lap("gradient")
        norm_gorb = float(np.linalg.norm(gradient[:ugg.nvar_orb]))
        norm_gci = float(np.linalg.norm(gradient[ugg.nvar_orb:]))
        macro_energy = float(np.real(e_tot))
        delta_energy = (None if previous_macro_energy is None else
                        macro_energy - previous_macro_energy)
        log.info(
            "macro iter %d : E = %.15g ; dE = %s ; |g_orb| = %.6g ; "
            "|g_ci| = %.6g",
            imacro, macro_energy,
            "N/A" if delta_energy is None else f"{delta_energy:.6g}",
            norm_gorb, norm_gci,
        )
        energy_is_converged = (
            delta_energy is not None and abs(delta_energy) < conv_tol
        )
        previous_macro_energy = macro_energy

        gradient_is_converged = (
            norm_gorb < conv_tol_grad and norm_gci < conv_tol_grad
        )
        if energy_is_converged and gradient_is_converged and imacro >= min_macro:
            converged = True
            break
        if imacro == max_macro or max_micro == 0 or gradient.size == 0:
            break

        if gradient_is_converged:
            # Verify the macro energy without perturbing stationary orbitals.
            continue

        weighted_gradient = metric * gradient
        micro_cycles = max_micro
        if max(norm_gorb, norm_gci) < 10 * conv_tol_grad:
            micro_cycles = max(max_micro, max_micro_near)
        initial_step, real_diagonal, floating_shift = _micro_initial_guess(
            weighted_gradient, _micro_diagonal(final_hop, metric), trust_radius, ugg=ugg,
        )
        if initial_step is not None:
            log.debug(
                "k-LASSCF diagonal initial step: |x0| = %.6g",
                np.linalg.norm(initial_step),
            )
        if floating_shift:
            log.debug(
                "Applying a floating k-LASSCF level shift of %.6g",
                floating_shift,
            )
        lap("micro initial guess")
        micro_basis, micro_hessian_basis = [], []

        def apply_metric_hessian(vector):
            tmv = (lib.logger.process_clock(), lib.logger.perf_counter())
            result = metric * np.asarray(final_hop._matvec(vector))
            hess_stats["n"] += 1
            hess_stats["cpu"] += lib.logger.process_clock() - tmv[0]
            hess_stats["wall"] += lib.logger.perf_counter() - tmv[1]
            return result + floating_shift * np.asarray(vector)

        def metric_hessian(vector):
            result = apply_metric_hessian(vector)
            # Retain orthonormal real Krylov vectors and their Hessian
            # images, reusing actions paid for by the iterative solver.
            trial = np.array(vector, dtype=np.complex128, copy=True)
            image = np.array(result, dtype=np.complex128, copy=True)
            original_norm = np.linalg.norm(trial)
            if original_norm and len(micro_basis) < micro_cycles + 1:
                for _ in range(2):
                    for q, hq in zip(micro_basis, micro_hessian_basis):
                        coefficient = np.real(np.vdot(q, trial))
                        trial -= coefficient * q
                        image -= coefficient * hq
                norm = np.linalg.norm(trial)
                if norm > 1e-10 * original_norm:
                    micro_basis.append(trial / norm)
                    micro_hessian_basis.append(image / norm)
            return result

        rhs_norm = float(np.linalg.norm(weighted_gradient))
        micro_rtol = min(
            0.5, micro_rtol_max,
            max(1e-12, conv_tol_grad / max(rhs_norm, 1e-30)),
        )
        log.info("    micro solve: maxiter = %d ; micro_rtol = %.12g ; "
                 "residual_tol = %.12g", micro_cycles, micro_rtol,
                 micro_rtol * rhs_norm)
        micro_count = [0]
        last_stable_step = [initial_step]
        # A Krylov iterate can have a worse unpreconditioned residual than
        # taking no step. Keep that baseline so a projected solve can recover
        # a useful direction rather than accepting an inferior linear solve.
        best_step = [np.zeros_like(weighted_gradient)]
        best_residual = [rhs_norm]

        def step_residual(step):
            hessian_step = _micro_hessian_action(
                step, micro_basis, micro_hessian_basis, apply_metric_hessian,
            )
            return weighted_gradient + hessian_step, hessian_step

        def micro_callback(step):
            micro_count[0] += 1
            if not np.all(np.isfinite(step)):
                raise _MicroIterationInstability("non-finite microiteration step")
            residual, hessian_step = step_residual(step)
            if not np.all(np.isfinite(residual)):
                raise _MicroIterationInstability("non-finite microiteration residual")
            last_stable_step[0] = np.array(step, copy=True)
            residual_norm = float(np.linalg.norm(residual))
            if residual_norm < best_residual[0]:
                best_step[0] = np.array(step, copy=True)
                best_residual[0] = residual_norm
            norm_xorb = np.linalg.norm(step[:ugg.nvar_orb])
            norm_xci = np.linalg.norm(step[ugg.nvar_orb:])
            log_norms = tuple(
                f"{norm:.1e}" if 0.0 < norm < 1e-5 else f"{norm:.5f}"
                for norm in (
                    np.linalg.norm(residual[:ugg.nvar_orb]),
                    np.linalg.norm(residual[ugg.nvar_orb:]),
                    norm_xorb, norm_xci,
                )
            )
            if log.verbose > lib.logger.INFO:
                model_energy = e_tot + np.real(np.vdot(
                    step,
                    weighted_gradient + 0.5 * (
                        hessian_step - floating_shift * step),
                )) / klas.nkpts
                log.info(
                    "       micro iter %d : E = %.15g ; |r_orb| = %s ; "
                    "|r_ci| = %s ; |x_orb| = %s ; |x_ci| = %s",
                    micro_count[0] - 1, np.real(model_energy),
                    *log_norms,
                )
            else:
                log.info(
                    "       micro iter %d : |r_orb| = %s ; |r_ci| = %s ; "
                    "|x_orb| = %s ; |x_ci| = %s",
                    micro_count[0] - 1, *log_norms,
                )
            if residual_norm <= micro_rtol * rhs_norm:
                raise _MicroIterationConverged

        solver_class = getattr(
            klas, "micro_solver", SolveScipyMINRESForCplx,
        )
        solver_kwargs = {
            # MINRES also has an operator/step-scaled stopping test. Use a
            # tight internal tolerance so the callback's ||r||/||g|| test
            # controls convergence for soft modes with large steps.
            "rtol": min(micro_rtol, 1e-12),
            "maxiter": micro_cycles,
            "callback": micro_callback,
        }
        if hasattr(ugg, "imaginary_mask"):
            solver_kwargs["imaginary_mask"] = ugg.imaginary_mask
        if real_diagonal is not None:
            solver_kwargs["real_hdiag"] = real_diagonal
        if getattr(klas, "micro_solver_compute_residual", False):
            solver_kwargs["compute_residual"] = True
        solver = solver_class(metric_hessian, **solver_kwargs)
        try:
            if initial_step is None:
                step, info = solver(weighted_gradient)
            else:
                step, info = solver(weighted_gradient, x0=initial_step)
        except _MicroIterationConverged:
            step, info = best_step[0], 0
        except _MicroIterationInstability as error:
            step = last_stable_step[0]
            if step is None:
                step = _limit_micro_step(-weighted_gradient, trust_radius)
            info = 0
            log.warn("Unstable k-LASSCF microiteration aborted: %s", error)
        total_microiterations += micro_count[0]
        if not np.all(np.isfinite(step)):
            log.warn("Discarding non-finite k-LASSCF micro-solver result")
            step = best_step[0]
        else:
            residual, _ = step_residual(step)
            if (not np.all(np.isfinite(residual)) or
                    np.linalg.norm(residual) > best_residual[0]):
                step = best_step[0]
        residual, _ = step_residual(step)
        log.debug(
            "k-LASSCF linear solve: |r|/|g| = %.6g ; target = %.6g",
            np.linalg.norm(residual) / max(rhs_norm, 1e-30), micro_rtol,
        )

        step_trust_radius = trust_radius
        step, shift, lowest_curvature = _regularize_micro_step(
            step, weighted_gradient, micro_basis, micro_hessian_basis,
            step_trust_radius, getattr(klas, "ah_level_shift", 1e-8),
        )
        if shift:
            log.debug(
                "Regularizing k-LASSCF micro Hessian: lowest curvature "
                "%.6g ; shift %.6g", lowest_curvature, shift,
            )
        if not np.all(np.isfinite(step)) or np.real(np.vdot(
                weighted_gradient, step)) >= 0.0:
            # A custom solver may not sample a usable Krylov subspace.
            step = -weighted_gradient
            log.warn("Using the negative gradient for the k-LASSCF step")

        step_norm = float(np.linalg.norm(step))
        step = _limit_micro_step(step, step_trust_radius)
        if np.linalg.norm(step) < step_norm:
            log.debug(
                "Scaling k-LASSCF step by %.6g", np.linalg.norm(step) / step_norm,
            )

        residual, _ = step_residual(step)
        residual = residual - floating_shift * step
        log.debug(
            "k-LASSCF model residual after step limiting: |r_orb| = %.6g ; "
            "|r_ci| = %.6g",
            np.linalg.norm(residual[:ugg.nvar_orb]),
            np.linalg.norm(residual[ugg.nvar_orb:]),
        )

        report_total(
            f"k-LASSCF macro iter {imacro} Hessian matvecs "
            f"(n = {hess_stats['n'] - hess_n0})",
            hess_stats["cpu"] - hess_t0[0], hess_stats["wall"] - hess_t0[1],
        )
        lap("micro solve + step regularization")
        accepted = _backtrack_macro_step(
            klas, final_hop, step, weighted_gradient, h2eff, e_tot,
            step_trust_radius, max_backtracks, log,
        )
        if accepted is None:
            log.warn("No decreasing k-LASSCF step found; retaining the keyframe")
            break
        lap("backtracking (ERIs + CI energies)")
        mo_coeff, ci, h2eff, accepted_energies = accepted
        (
            casdm1frs, casdm1s_sub, dm1s_kpts, veff_kpts,
        ) = _make_keyframe_densities(klas, mo_coeff, ci)
        lap("keyframe densities")

    end_macro()
    if final_hop is None:
        raise RuntimeError("k-LASSCF failed to build a Hessian keyframe")

    mo_energy = _get_mo_energy(final_hop)
    veff = veff_kpts
    log.info(
        "k-LASSCF %s after %d macroiterations and %d microiterations",
        "converged" if converged else "not converged", imacro + 1,
        total_microiterations,
    )
    log.info(
        "k-LASSCF E = %.15g ; |g_orb| = %.6g ; |g_ci| = %.6g",
        np.real(e_tot), norm_gorb, norm_gci,
    )
    for label, (cpu, wall) in sorted(
            step_times.items(), key=lambda x: -x[1][1]):
        report_total(f"k-LASSCF total {label}", cpu, wall)
    report_total(
        f"k-LASSCF total Hessian matvecs (n = {hess_stats['n']}, "
        "included in micro solve)", hess_stats["cpu"], hess_stats["wall"],
    )
    for i, (cpu, wall) in enumerate(macro_times):
        report_total(f"k-LASSCF total macro iter {i}", cpu, wall)
    log.timer("k-LASSCF kernel", *t0)
    return (
        converged, e_tot, e_states, mo_energy, mo_coeff, e_cas, e_lexc,
        ci, h2eff, veff,
    )


def _klasscf_kernel_method(
        self, mo_coeff=None, ci0=None, conv_tol_grad=None, verbose=None,
        _kern=None, conv_tol=None):
    """Run k-LASSCF and store the final result on this object."""
    if mo_coeff is None:
        mo_coeff = self.mo_coeff
    else:
        self.mo_coeff = mo_coeff
    if ci0 is None:
        ci0 = self.ci
    if verbose is None:
        verbose = self.verbose
    if conv_tol_grad is None:
        conv_tol_grad = self.conv_tol_grad
    if conv_tol is None:
        conv_tol = self.conv_tol
    if _kern is None:
        _kern = self._kern

    if self.verbose >= lib.logger.WARN:
        self.check_sanity()
    self.dump_flags(verbose)

    result = _kern(
        mo_coeff=mo_coeff, ci0=ci0,
        conv_tol_grad=conv_tol_grad, verbose=verbose, conv_tol=conv_tol,
    )
    (
        self.converged, self.e_tot, self.e_states, self.mo_energy,
        self.mo_coeff, self.e_cas, self.e_lexc, self.ci, h2eff, veff,
    ) = result
    self._finalize(method="k-LASSCF")
    return self.e_tot, self.e_cas, self.ci, self.mo_coeff, self.mo_energy


class PBCLASSCFNoSymm(PBCLASCINoSymm):
    """Periodic LASSCF object without translation-adapted CI packing."""

    # Absolute macro energy change in Hartree per primitive cell.
    conv_tol = 1e-7

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._keys.add("conv_tol")

    _hop = KLASSCF_HessianOperator
    _kern = kernel
    micro_solver = SolveScipyMINRESForCplx
    micro_solver_compute_residual = False
    # Cap MINRES rtol so that small outer gradients do not loosen inner solves.
    micro_rtol_max = 1e-3
    max_cycle_micro_near_convergence = 20
    max_step_backtracks = 8
    get_hop = get_hop
    kernel = _klasscf_kernel_method


def kLASSCF(
        kmf, ncas, nelecas, ncore=None, spin_mult=None, kmesh=None,
        kpts=None, trans_sym=False, ref_cell=0, *, charge=None,
        charged_spin=None, charged_spin_mult=None):
    """Create a periodic LASSCF macro/micro optimizer.

    trans_sym=True returns PBCLASSCFTransSymm, which shares one CI vector
    between all cells. ref_cell selects its reference cell.

    Charge +1 removes one active electron from ref_cell and charge -1 adds
    one. Supply neutral per-cell occupations in nelecas. A localized charge
    makes the cells unequal, so it requires trans_sym=False.
    """
    if trans_sym and charge:
        raise ValueError("charged k-LASSCF requires trans_sym=False")
    klas = kLASCI(
        kmf, ncas, nelecas, ncore=ncore, spin_mult=spin_mult,
        kmesh=kmesh, kpts=kpts, trans_sym=False,
        ref_cell=0 if trans_sym else ref_cell, charge=charge,
        charged_spin=charged_spin, charged_spin_mult=charged_spin_mult,
    )
    if trans_sym:
        # Imported here because klasscf_transsym imports this module.
        from mrh.my_pyscf.pbc.mcscf.klasscf_transsym import PBCLASSCFTransSymm
        klas.__class__ = PBCLASSCFTransSymm
        klas.set_ref_cell(ref_cell)
        return klas.check_trans_symm()
    klas.__class__ = PBCLASSCFNoSymm
    return klas

# Install the common gradient and Hessian interfaces on the periodic LAS
# variants. Translation-adapted response equations are not implemented here.
for _klass in (PBCLASCINoSymm, PBCLASCITransSymm):
    _klass._klasscf_eris = _ERIS
    _klass._ugg = KLASSCF_UnitaryGroupGenerators
    _klass._hop = KLASSCF_HessianOperator
    _klass.get_ugg = get_ugg
    _klass.get_grad_ci = get_grad_ci
    _klass.get_grad_orb = get_grad_orb
    _klass.get_grad = get_grad
    _klass.get_hop = get_hop
