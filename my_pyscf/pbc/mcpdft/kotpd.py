# !/bin/bash

import numpy as np
from pyscf.lib import logger

from pyscf.dft.numint import _dot_ao_dm

# Author: Bhavnesh Jangid

def _grid_ao2mo_kpts(cell, ao, mo_coeff, non0tab=None,
                     shls_slice=None, ao_loc=None):
    r'''
    Transform MO values on grid, independently at each k-point.
    ao[k, deriv, grid, AO] . mo_coeff[k, AO, MO] -> mo[k, deriv, grid, MO]
    args:
        cell : pyscf.pbc.gto.Cell
            Periodic cell object.
        ao : ndarray
            AO values with shape
                (nkpts, nderiv, ngrids, nao)
        mo_coeff : ndarray
            MO coefficients with shape
    
    kwargs:
        non0tab : ndarray or None
            Shell-screening mask for the current grid block. The same
            non0tab is used for every k-point.
        shls_slice : tuple or None
            AO shell range.
        ao_loc : ndarray or None
            AO offsets for each shell.

    returns:
        mo : ndarray
            MO values with shape
                (nkpts, nderiv, ngrids, nmo)
            The underlying storage is arranged so that the grid index
            is contiguous for each derivative, MO, and k-point.
    '''

    ao = np.asarray(ao)
    mo_coeff = np.asarray(mo_coeff)

    assert ao.ndim == 4, 'ao must have shape (nkpts, nderiv, ngrids, nao)'
    assert mo_coeff.ndim == 3, 'mo_coeff must have shape (nkpts, nao, nmo)'
    nkpts, nderiv, ngrids, nao = ao.shape
    nkpts_, nao_, nmo = mo_coeff.shape
    assert nkpts == nkpts_ and nao == nao_, 'ao and mo_coeff must have compatible shapes'

    if shls_slice is None: shls_slice = (0, cell.nbas)
    if ao_loc is None: ao_loc = cell.ao_loc_nr()

    dtype = np.result_type(ao.dtype, mo_coeff.dtype)

    mo = np.empty((nkpts, nderiv, nmo, ngrids), 
                  dtype=dtype, order='C',)
    mo = mo.transpose(0, 1, 3, 2)

    for k in range(nkpts):
        for ideriv in range(nderiv):
            mo[k, ideriv] = _dot_ao_dm(
                cell,
                ao[k, ideriv],
                mo_coeff[k],
                non0tab,
                shls_slice,
                ao_loc,
                out=mo[k, ideriv],)
    return mo


def _contract_pair_cumulant(grid2amo, cascm2, kconserv):
    """Contract orbital pairs grouped by the momentum they transfer."""
    nkpts, ngrids, ncas = grid2amo.shape
    pair_size = ncas * ncas
    right_width = nkpts * pair_size
    dtype = np.result_type(grid2amo.dtype, cascm2.dtype)
    result = np.zeros(ngrids, dtype=dtype)
    if not ncas or not ngrids:
        return result
    values = np.ascontiguousarray(grid2amo.transpose(0, 2, 1))
    values_conj = values.conj()

    # Left pairs with the same momentum transfer share their right partners.
    # Key by the complete lookup row so irregular k-point lists also work.
    groups = {}
    for k1, k2 in np.ndindex(nkpts, nkpts):
        groups.setdefault(tuple(kconserv[k1, k2]), []).append((k1, k2))

    for partners, pairs in groups.items():
        k1s, k2s = np.asarray(pairs).T
        left_width = len(pairs) * pair_size
        if nkpts == 1:
            kernel = cascm2[0, 0, 0].reshape(left_width, right_width)
        else:
            blocks = cascm2[k1s, k2s].reshape(len(pairs), nkpts, pair_size, pair_size)
            kernel = np.ascontiguousarray(blocks.transpose(0, 2, 1, 3))
            kernel = kernel.reshape(left_width, right_width)
        left_bra, left_ket = values_conj[k1s], values[k2s]
        right_ket = values[np.asarray(partners)]
        # Keep each grid-dependent pair array and GEMM result within 16 MiB.
        grid_block = max(1, (16 * 1024**2) // (max(left_width, right_width) * dtype.itemsize))
        for start in range(0, ngrids, grid_block):
            points = slice(start, start + grid_block)
            left = (left_bra[:, :, None, points] * left_ket[:, None, :, points])
            right = (values_conj[:, :, None, points] * right_ket[:, None, :, points])
            left = left.reshape(left_width, -1)
            right = right.reshape(right_width, -1)
            result[points] += np.einsum("pg,pg->g", kernel.T @ left, right)
    return result


def get_ontop_pair_density_kpts(ot, rho, ao, cascm2, mo_cas,
        kconserv, deriv=0, non0tab=None):
    r'''
    Compute the on-top pair density for a k-point sampled
    multiconfigurational wave function:
        Pi(r) = rho_alpha(r) * rho_beta(r) + Lambda(r) / 2

    Here:
        Lambda(r) = 1 /(2 *Nk**2)
            * sum_{k1,k2,k3}
            * sum_{u,v,x,y}
                phi_{u,k1}^*(r)
                phi_{v,k2}(r)
                cascm2[k1,k2,k3,u,v,x,y]
                phi_{x,k3}^*(r)
                phi_{y,k4}(r)

    and k4 is determined from momentum conservation:

        k1 - k2 + k3 - k4 = G.

    Args:
        ot :
            On-top pair-density functional object.
        rho :  (2, *, ngrids)
            Spin-separated, k-point averaged density.
            Note: rho[0] and rho[1] must already include the scaling factor of
            1 / Nk k-point averaging.
        ao : ndarray (nkpts, [comp], ngrids, nao)
            Periodic AO values on the numerical grid.
            comp can be 1 or 4, and so on. 
        cascm2 : ndarray (nkpts, nkpts, nkpts, ncas, ncas, ncas, ncas)
            Spin-summed active-space two-body cumulant.
            The first three k-point indices correspond to
            k1, k2, and k3. The fourth k-point is obtained from
            momentum conservation.
        mo_cas : ndarray of shape (nkpts, nao, ncas)
            Active molecular-orbital coefficients at each k-point.
        kconserv : ndarray of shape (nkpts, nkpts, nkpts)
            k-point conservation table
    Kwargs:
        deriv : int
            Only deriv=0 is implemented.
        non0tab :
            Included for compatibility. Not used in this direct
            implementation.
    Returns:
        Pi : ndarray of shape (ngrids,)
            On-top pair density.
    '''
    assert deriv <= 0, 'Only zeroth-order on-top pair density is implemented'

    rho_reshape = False
    ao_reshape = False

    rho = np.asarray(rho)
    ao = np.asarray(ao)
    cascm2 = np.asarray(cascm2)
    mo_cas = np.asarray(mo_cas)
    kconserv = np.asarray(kconserv)

    # Some sanity checks:
    assert mo_cas.shape[0] == ao.shape[0] == cascm2.shape[0]

    if rho.ndim == 2 and rho.shape[0] == 2:
        rho = np.expand_dims(rho, 1)
        rho_reshape = True
    
    nkpts = mo_cas.shape[0]
    ngrids, _ = ao.shape[-2:]
    
    if ao.ndim == 3 and ao.shape[0] == nkpts:
        ao = np.expand_dims(ao, 1)
        ao_reshape = True

    assert rho.ndim == 3 and rho.shape[0] == 2, 'rho must have shape (2,*,ngrids)'
    assert ao.ndim == 4 and ao.shape[0] == nkpts, 'ao must have shape (nkpts,[comp],ngrids,nao)'
   
    # Evaluate active Bloch MOs on the grid:
    #     phi[k,g,u] = sum_mu ao[k,g,mu] * C[k,mu,u]
    t0 = (logger.process_clock (), logger.perf_counter ())

    grid2amo = _grid_ao2mo_kpts(ot.cell, ao[:, 0][:, None, :, :], 
                                mo_cas,non0tab=non0tab,)[:, 0]
    dtype = np.result_type(rho.dtype, grid2amo.dtype, cascm2.dtype,)
    Pi_shape = ((1,4,5)[deriv], rho.shape[-1])
    Pi = np.zeros(Pi_shape, dtype=dtype)

    # Disconnected contribution. Note that, rho is assumed to already be
    # k-point averaged.
    # Pi = rho_alpha * rho_beta
    Pi[0] += rho[0, 0] * rho[1, 0]

    Pi_connected = _contract_pair_cumulant(grid2amo, cascm2, kconserv)
    Pi[0] += Pi_connected / (2.0 * nkpts**2)
    logger.timer_debug1(ot, 'otpd takes: ', *t0)

    if rho_reshape:
        rho = np.squeeze(rho, 1)
        Pi = Pi.reshape(Pi.shape[1])
    if ao_reshape:
        ao = np.squeeze(ao, 1)
    return Pi.real




