"""kLAS-PDFT for translation-symmetric references, without the active 2-RDM.

_kLASPDFT builds the (nk*ncas)**4 active 2-RDM, and the integrals of the same size
for hybrid functionals. With equal cells, the RDMs of one cell are enough:

1-RDM
    It is diagonal in the cells, so its active block is the same at every k.

2-RDM
    Its cumulant is zero unless all four orbitals are on the same cell. With the
    Wannier orbitals w_f of cell f, the on-top pair density is

        Pi(r) = rho_a(r) rho_b(r) + 1/2 sum_f C_pqrs w*_fp w_fq w*_fr w_fs

    and the cumulant energy per cell needs only the integrals of one cell.

Only translated functionals are supported: fully translated ones need the gradient
of the on-top pair density.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from pyscf import lib

from mrh.my_pyscf.pbc.mcpdft import _dms
from mrh.my_pyscf.pbc.mcpdft.klaspdft import _kLASPDFT
from mrh.my_pyscf.pbc.mcpdft.kmcpdft import _energy_mcwfn_from_kpts
from mrh.my_pyscf.pbc.mcscf.klasscf_transsym import (
    PBCLASSCFTransSymm, fragment_cumulant,
)
from mrh.my_pyscf.pbc.util.wannier import get_wannier_orbs

# Author: Bhavnesh Jangid

# Largest number of grid points treated by one thread at a time
GRID_BLOCK = 512


def get_cell_phases(las, mo_active):
    """Phases of the Bloch orbitals in the Wannier orbitals, shape (nk, ncell)."""
    nkpts, ncas = mo_active.shape[0], mo_active.shape[2]
    phase = get_wannier_orbs(las._scf, las.kmesh, mo_active)[-1]
    return np.einsum('kafa->kf', phase.reshape(nkpts, ncas, nkpts, ncas)) / ncas


def energy_ot(ot, states, mo_active, casdm1s_kpts, dm1s, max_memory):
    """On-top energies per cell for all states, from one loop over the grid.

    Args:
        ot: Translated on-top functional.
        states: Object with nstates, phase (nk, ncell), and
            ontop_density(wannier), the active part of Pi(r) for all states.
        mo_active: Active Bloch orbitals, (nk, nao, ncas).
        casdm1s_kpts: Active 1-RDMs <q^+ p>, (nstates, 2, nk, ncas, ncas).
        dm1s: Total AO density matrices, (nstates, 2, nk, nao, nao).
        max_memory: In MB.
    """
    energies = np.zeros(states.nstates)
    if ot.xctype == 'HF':
        return energies
    if ot.Pi_deriv > 0:
        raise NotImplementedError("fully translated functionals need the gradient "
                                  "of the on-top pair density")
    ni = ot._numint
    nkpts, nao, n = mo_active.shape
    evaluators = [[ni._gen_rho_evaluator(ot.cell, dm, 1, False)[0] for dm in spins]
                  for spins in dm1s]
    nthreads = lib.num_threads()
    # A few arrays with nk*n*n numbers per grid point in every thread. Small blocks
    # also stay in the processor cache.
    rows = int(.25e6 * max_memory / (64 * nkpts * n**2 * nthreads))
    rows = max(1, min(GRID_BLOCK, rows))

    def active_densities(bloch):
        """Pair densities and spin densities of the active electrons on some points."""
        wannier = np.einsum('kgp,kf->gfp', bloch, states.phase,
                            optimize=True) / np.sqrt(nkpts)
        # (nk, nstates*2, ngrids, n) for all states at once
        half = bloch[:, None] @ dm_active
        spin_density = np.einsum('ksgq,kgq->sg', half, bloch.conj()).real / nkpts
        return states.ontop_density(wannier), spin_density.reshape(states.nstates, 2, -1)

    dm_active = np.asarray(casdm1s_kpts).reshape(-1, nkpts, n, n).swapaxes(0, 1)
    for ao_k1, ao_k2, mask, weight, _ in ni.block_loop(
            ot.cell, ot.grids, nao, deriv=ot.dens_deriv, kpts=np.asarray(ot.kpts),
            max_memory=max_memory):
        ao = np.asarray(ao_k2)
        if ao.ndim == 4:
            ao = ao[:, 0]
        bloch = np.stack([ao[k] @ mo_active[k] for k in range(nkpts)])
        blocks = [bloch[:, start:start + rows] for start in range(0, len(weight), rows)]
        if nthreads > 1 and len(blocks) > 1:
            with ThreadPoolExecutor(min(nthreads, len(blocks))) as pool:
                parts = list(pool.map(active_densities, blocks))
        else:
            parts = [active_densities(block) for block in blocks]
        pair_density, spin_density = (np.concatenate(part, axis=-1) for part in zip(*parts))
        for state, make_rho in enumerate(evaluators):
            rho = np.asarray([make(0, ao_k1, mask, ot.xctype).real for make in make_rho])
            density = rho[:, 0] if rho.ndim == 3 else rho
            # Active density of each spin, as part of the total density
            spin_active = spin_density[state]
            # Core electrons are uncorrelated: only active pairs differ from
            # the product of the spin densities.
            pi = density[0] * density[1] - spin_active[0] * spin_active[1]
            pi = pi + pair_density[state]
            if rho.ndim == 2:
                rho = rho[:, None]
            energies[state] += ot.eval_ot(
                rho, pi[None], dderiv=0, weights=weight)[0].dot(weight)
    return energies


class NeutralState:
    """On-top pair density of a product of equal cells.

    casdm1s <p^+ q> and casdm2 are the RDMs of one cell; phase comes from get_cell_phases.
    """

    nstates = 1

    def __init__(self, casdm1s, casdm2, phase):
        self.phase = phase
        self.casdm1s = casdm1s
        self.cascm2 = fragment_cumulant(casdm1s, casdm2)

    def ontop_density(self, orbitals):
        """Active part of Pi(r), shape (1, ngrids).

        orbitals has shape (ngrids, ncell, n): Wannier orbitals of every cell.
        """
        ngrids, ncell, n = orbitals.shape
        pairs = (orbitals.conj()[:, :, :, None] * orbitals[:, :, None, :]).reshape(-1, n*n)
        alpha, beta = ((pairs @ dm.ravel()).reshape(ngrids, ncell).sum(axis=1)
                       for dm in self.casdm1s)
        cumulant = np.einsum('xp,xp->x', pairs @ self.cascm2.reshape(n*n, n*n), pairs)
        cumulant = cumulant.reshape(ngrids, ncell).sum(axis=1)
        return (alpha * beta + .5 * cumulant).real[None]


class _kLASPDFTTransSymm(_kLASPDFT):
    """kLAS-PDFT for equal cells; all active RDMs are those of one cell."""

    # Also used for KLASCI(trans_sym=True), which does not define them.
    get_ref_ci = PBCLASSCFTransSymm.get_ref_ci
    make_ref_casdm12 = PBCLASSCFTransSymm.make_ref_casdm12
    get_h2frag = PBCLASSCFTransSymm.get_h2frag

    def make_one_casdm1s(self, ci=None, state=0):
        """Spin-separated 1-RDM <q^+ p> of one cell, (2, ncas, ncas)."""
        self._check_state(state)
        return self.make_ref_casdm12(ci)[0].swapaxes(-1, -2)

    def make_one_casdm2(self, ci=None, state=0):
        """Spin-summed 2-RDM of one cell, (ncas,)*4."""
        self._check_state(state)
        return self.make_ref_casdm12(ci)[1]

    def _check_state(self, state):
        if state != 0:
            raise ValueError("translation-symmetric kLAS-PDFT supports one root; "
                             f"got state {state}")

    def _get_rdms(self, mo_coeff, ci, state, casdm1s, casdm2):
        mo_coeff = np.asarray(self.mo_coeff if mo_coeff is None else mo_coeff)
        if casdm1s is None:
            casdm1s = self.make_one_casdm1s(ci, state=state)
        if casdm2 is None:
            casdm2 = self.make_one_casdm2(ci, state=state)
        casdm1s_kpts = np.repeat(casdm1s[:, None], self.nkpts, axis=1)
        return mo_coeff, casdm1s, casdm2, casdm1s_kpts

    def get_cumulant_energy(self, casdm1s, casdm2, cascm2_kpts, mo_coeff, h2eff=None):
        """Cumulant energy per cell from the RDMs and integrals of one cell.

        cascm2_kpts is unused, as in the parent class.
        """
        if h2eff is None:
            h2eff = self.get_h2frag(mo_coeff)
        cascm2 = fragment_cumulant(casdm1s.swapaxes(-1, -2), casdm2)
        return .5 * np.tensordot(h2eff, cascm2, axes=4)

    def energy_mcwfn(self, mo_coeff=None, ci=None, ot=None, state=0,
                     casdm1s=None, casdm2=None, verbose=None):
        """V_nn + E_1 + E_j + hyb (E_x + E_c) per cell."""
        mo_coeff, casdm1s, casdm2, casdm1s_kpts = self._get_rdms(
            mo_coeff, ci, state, casdm1s, casdm2)
        return _energy_mcwfn_from_kpts(
            self, casdm1s_kpts, None, mo_coeff=mo_coeff, ot=ot, verbose=verbose,
            cumulant_energy=lambda: self.get_cumulant_energy(
                casdm1s, casdm2, None, mo_coeff))

    def energy_dft(self, mo_coeff=None, ci=None, ot=None, state=0,
                   casdm1s=None, casdm2=None, max_memory=None):
        """On-top energy per cell."""
        ot = self.otfnal if ot is None else ot
        max_memory = self.max_memory if max_memory is None else max_memory
        mo_coeff, casdm1s, casdm2, casdm1s_kpts = self._get_rdms(
            mo_coeff, ci, state, casdm1s, casdm2)
        dm1s = np.asarray(_dms.casdm1s_kpts_to_dm1s(self, casdm1s_kpts, mo_coeff, self.ncore))
        active = mo_coeff[:, :, self.ncore:self.ncore + self.ncas]
        states = NeutralState(casdm1s.swapaxes(-1, -2), casdm2,
                              get_cell_phases(self, active))
        return energy_ot(ot, states, active, casdm1s_kpts[None], dm1s[None], max_memory)[0]
