"""Cached DF pair transforms and batched periodic orbital-response ERIs.

The RAM and HDF5 output paths share exactly the same contractions. Disk
output uses three datasets instead of one dataset per k-point triple.
Pair factors spill to a temporary HDF5 file when their RAM budget is full.
"""

# Author: Bhavnesh Jangid

from itertools import groupby

import numpy as np

from pyscf import lib
from pyscf.ao2mo import _ao2mo
from pyscf.pbc.df.df_ao2mo import _conc_mos, gamma_point
from pyscf.pbc.lib import kpts_helper
from mrh.my_pyscf.pbc.util.checks import _check_shape

class _PairCache:
    '''Store MO-transformed DF three-index factors L[Q,p,q] per k-point pair.

    Each key is a pair (ki, kj); its value is the auxiliary-index-ordered
    list of complex (naux_chunk, nmo, nmo) blocks produced by
    ``_transform_pairs``. Blocks are held in RAM until their total size
    would exceed ``max_mem``; then everything is moved to a temporary
    HDF5 file (one growable (naux, nmo, nmo) dataset per pair) and later
    blocks are written there directly. ``max_mem == 0`` starts on disk.

    Attributes:
        max_mem : RAM budget for cached blocks, in MB.
        nmo : orbital dimension of both MO indices.
        arrays : {pair: [ndarray, ...]} in-RAM blocks (empty once spilled).
        file : None while in RAM, else the H5TmpFile.
        mem : MB currently held in ``arrays``.
        naux : {pair: total auxiliary rows stored}.
        signs : {pair: int8 array (naux,)} sign of each auxiliary row from
            ``sr_loop`` (+1/-1); available after :meth:`finish`.

    Usage: :meth:`append` blocks, call :meth:`finish`, then :meth:`read`
    row ranges/orbital slices; the file is closed by ``_finished`` (also
    called from ``__del__``).
    '''
    def __init__(self, max_mem, nmo):
        self.max_mem = max_mem
        self.nmo = nmo
        self.arrays = {}
        self.file = None
        self.mem = 0
        self.naux = {}
        self.signs = {}
        self._sign_chunks = {}
        if max_mem == 0:
            self._spill()

    @staticmethod
    def _key(pair):
        return f'{pair[0]}_{pair[1]}'

    def _dataset(self, pair):
        key = self._key(pair)
        if key not in self.file:
            self.file.create_dataset(key, shape=(0, self.nmo, self.nmo),
                                     maxshape=(None, self.nmo, self.nmo), dtype=complex)
        return self.file[key]

    def _write(self, pair, array):
        dataset = self._dataset(pair)
        start = dataset.shape[0]
        dataset.resize(start + len(array), axis=0)
        dataset[start:] = array

    def _spill(self):
        self.file = lib.H5TmpFile()
        for pair, chunks in self.arrays.items():
            for array in chunks:
                self._write(pair, array)
        self.arrays.clear()
        self.mem = 0

    def append(self, pair, array, sign):
        self.naux[pair] = self.naux.get(pair, 0) + len(array)
        self._sign_chunks.setdefault(pair, []).append(np.full(len(array), sign, dtype=np.int8))
        if self.file is None and self.mem + array.nbytes / 1e6 > self.max_mem:
            self._spill()
        if self.file is None:
            self.arrays.setdefault(pair, []).append(array)
            self.mem += array.nbytes / 1e6
        else:
            self._write(pair, array)

    def finish(self):
        self.signs = {pair: np.concatenate(chunks) 
                      for pair, chunks in self._sign_chunks.items()}
        self._sign_chunks.clear()
        if self.file is not None:
            self.file.flush()

    def read(self, pair, start, stop, orbital_slices):
        first, second = orbital_slices
        if self.file is not None:
            return self.file[self._key(pair)][start:stop, first, second]
        offset = 0
        selected = []
        for array in self.arrays[pair]:
            end = offset + len(array)
            if start < end and stop > offset:
                selected.append(array[max(0, start-offset):min(len(array), stop-offset), first, second])
            offset = end
            if offset >= stop:
                break
        return selected[0] if len(selected) == 1 else np.concatenate(selected, axis=0)

    def _finished(self):
        '''Flush and close the temporary file, if any. Safe to call twice.'''
        handle = getattr(self, 'file', None)
        self.file = None
        if handle is not None:
            try:
                if handle.id and handle.id.valid:
                    handle.flush()
                handle.close()
            except (AttributeError, ValueError, ImportError):
                pass

    def __del__(self):
        self._finished()


def _iter_pair_factors(mydf, mo, kpts, workspace_bytes, mo_right=None):
    """Yield (pair, L[Q,p,q] block, sign) for all k-point pairs, pair by pair.

    p runs over mo and q over mo_right (default: mo).
    """
    if mo_right is None:
        mo_right = mo
    nkpts, nao, nmo = mo.shape
    nright = mo_right.shape[2]
    # Bound the complex AO buffer, transformed block, and unpacking workspace.
    rows = max(1, min(mydf.blockdim, int(workspace_bytes // (64 * (nao**2 + nmo**2)))))
    for pair in np.ndindex((nkpts, nkpts)):
        _, _, combined, orbital_slice = _conc_mos(mo[pair[0]], mo_right[pair[1]])
        for real, imag, sign in mydf.sr_loop(kpts[list(pair)], workspace_bytes / 1e6,
                                          False, rows):
            transformed = _ao2mo.r_e2(real + 1j * imag, combined, orbital_slice, [], None)
            yield pair, transformed.reshape(-1, nmo, nright), sign


def _transform_pairs(mydf, mo, kpts, cache, workspace_bytes):
    for pair, block, sign in _iter_pair_factors(mydf, mo, kpts, workspace_bytes):
        cache.append(pair, block, sign)
    for pair in np.ndindex((len(kpts),) * 2):
        if pair not in cache.naux:
            raise ValueError(f'No DF auxiliary factors for k-point pair {pair}')
    cache.finish()


def _transfer_groups(kconserv, cache):
    groups = {}
    for pair in np.ndindex(kconserv.shape[:2]):
        mapping = tuple(int(k) for k in kconserv[pair])
        groups.setdefault(mapping, []).append(pair)
    for mapping, left in groups.items():
        reference = cache.signs[left[0]]
        for pair in left + list(enumerate(mapping)):
            if not np.array_equal(cache.signs[pair], reference):
                raise ValueError('Incompatible DF auxiliary rows/signs for a conserving transfer')
    return groups


def _channel(cache, groups, output, shape, left_slice, right_slice, nkpts, workspace_bytes):
    nleft, nright = shape[0] * shape[1], shape[2] * shape[3]
    # Allow for an accumulator, GEMM result, orbital reshaping, and signed inputs.
    pair_batch = max(1, min(nkpts, int(np.sqrt(workspace_bytes / (64 * nleft * nright)))))
    for mapping, left_pairs in groups.items():
        signs = cache.signs[left_pairs[0]]
        for left_start in range(0, len(left_pairs), pair_batch):
            left = left_pairs[left_start:left_start + pair_batch]
            for right_start in range(0, nkpts, pair_batch):
                right_stop = min(nkpts, right_start + pair_batch)
                right = [(k, mapping[k]) for k in range(right_start, right_stop)]
                integral = np.zeros((len(left) * nleft, len(right) * nright), dtype=complex)
                aux_batch = max(1, int(workspace_bytes // (64 * (len(left)*nleft + len(right)*nright))))
                for start in range(0, len(signs), aux_batch):
                    stop = min(len(signs), start + aux_batch)
                    zij = np.concatenate([cache.read(pair, start, stop, left_slice).reshape(stop-start, nleft)
                                          for pair in left], axis=1)
                    zkl = np.concatenate([cache.read(pair, start, stop, right_slice).reshape(stop-start, nright)
                                          for pair in right], axis=1)
                    zkl *= signs[start:stop, None]
                    # Deliberately no conjugation: PySCF uses Zij.T @ Zkl.
                    integral += zij.T @ zkl
                integral /= nkpts
                blocks = integral.reshape(len(left), nleft, len(right), nright)
                blocks = blocks.transpose(0, 2, 1, 3).reshape(len(left), len(right), *shape)
                if output.dtype.kind != 'c':
                    blocks = blocks.real
                # Each write covers a contiguous run of k3, including on HDF5.
                for position, (ki, kj) in enumerate(left):
                    output[ki, kj, right_start:right_stop] = blocks[position]


def _core_terms_block(z, sign, ncore, nkpts):
    """Contribution of the rows z[Q,p,q] of one pair (k,k) to j_pc and k_pc."""
    diagonal = np.diagonal(z, axis1=1, axis2=2)
    j = diagonal.T @ (diagonal[:, :ncore] * sign[:, None]) / nkpts
    pa, ap = z[:, :, :ncore], z[:, :ncore, :]
    exchange = np.einsum('Lpc,Lpc,L->pc', pa, pa, sign) / (3 * nkpts)
    exchange += 2 * np.einsum('Lpc,Lcp,L->pc', pa, ap, sign).conj() / (3 * nkpts)
    return j, exchange


def _core_terms(cache, nkpts, nmo, ncore, dtype, workspace_bytes):
    j_pc = np.zeros((nkpts, nmo, ncore), dtype=dtype)
    k_pc = np.zeros_like(j_pc)
    if ncore == 0:
        return j_pc, k_pc
    rows = max(1, int(workspace_bytes // (64 * nmo**2)))
    for k in range(nkpts):
        signs = cache.signs[k, k]
        for start in range(0, len(signs), rows):
            stop = min(len(signs), start + rows)
            z = cache.read((k, k), start, stop, (slice(None), slice(None)))
            j, exchange = _core_terms_block(z, signs[start:stop], ncore, nkpts)
            j_pc[k] += j if np.dtype(dtype).kind == 'c' else j.real
            k_pc[k] += exchange if np.dtype(dtype).kind == 'c' else exchange.real
    return j_pc, k_pc


def build_eris(kcasscf, mo_coeff, ncore, ncas, *, disk=False, level=1):
    """Build ppaa, papa, paap and core terms with a bounded factor workspace.

    Returns (eris, j_pc, k_pc, hcore). Outputs is a dict of arrays for
    direct mode, or an open HDF5 file with one dataset per channel for disk
    mode. The caller owns the returned HDF5 file. All factor files are closed.
    """
    mydf = kcasscf._scf.with_df
    kpts = np.asarray(kcasscf._scf.kpts)
    mo_coeff = np.asarray(mo_coeff)
    nkpts, nao, nmo = mo_coeff.shape
    nocc = ncore + ncas
    if len(kpts) != nkpts or not 0 <= ncore < nocc <= nmo:
        raise ValueError('Invalid k-point or active-space dimensions')
    dtype = np.float64 if gamma_point(kpts) and not np.iscomplexobj(mo_coeff) else np.complex128
    mo_kpts = np.asarray(mo_coeff, dtype=complex)
    active = slice(ncore, nocc)
    shapes = {'ppaa': (nmo, nmo, ncas, ncas), 
              'papa': (nmo, ncas, nmo, ncas),
              'paap': (nmo, ncas, ncas, nmo)}
    output_bytes = sum(nkpts**3 * int(np.prod(shape)) * np.dtype(dtype).itemsize 
                       for shape in shapes.values())
    available = (kcasscf.max_memory - lib.current_memory()[0]) * 1e6
    if not disk:
        available -= output_bytes
    # Keep a margin for hcore, Python objects, and BLAS buffers.
    workspace_bytes = max(1e6, available * 0.4)
    cache_mem = 0 if disk else max(0, available * 0.4) / 1e6
    cache = _PairCache(cache_mem, nmo)
    eris = lib.H5TmpFile() if disk else {}
    log = lib.logger.new_logger(kcasscf)
    t1 = (lib.logger.process_clock(), lib.logger.perf_counter())
    try:
        if mydf._cderi is None:
            mydf.build()
        _transform_pairs(mydf, mo_kpts, kpts, cache, workspace_bytes)
        groups = _transfer_groups(kpts_helper.get_kconserv(mydf.cell, kpts), cache)
        log.debug('DF pair cache: %s; batch workspace %.2f MB',
                  'HDF5' if cache.file is not None else 'RAM', workspace_bytes / 1e6)
        t1 = log.timer('density fitting ao2mo Lpq (shared pair cache)', *t1)
        for name, left, right in (
                ('ppaa', (slice(None), slice(None)), (active, active)),
                ('papa', (slice(None), active), (slice(None), active)),
                ('paap', (slice(None), active), (active, slice(None)))):
            full_shape = (nkpts,) * 3 + shapes[name]
            if disk:
                output = eris.create_dataset(name, shape=full_shape, dtype=dtype)
            else:
                output = eris[name] = np.empty(full_shape, dtype=dtype)
            _channel(cache, groups, output, shapes[name], left, right, nkpts, workspace_bytes)
            t1 = log.timer(f'density fitting ao2mo {name}', *t1)
        j_pc, k_pc = _core_terms(cache, nkpts, nmo, ncore, dtype, workspace_bytes) if level == 1 else (None, None)
        t1 = log.timer('density fitting ao2mo j_pc, k_pc', *t1)
        hcore = kcasscf.get_hcore()
        log.timer('hcore generation', *t1)
        if disk:
            eris.flush()
        return eris, j_pc, k_pc, hcore
    except BaseException:
        if disk:
            eris.close()
        raise
    finally:
        cache._finished()


def build_cas_eris(mc, mo_cas_kpts, kconserv=None):
    """Build active Bloch ERIs, including the periodic 1/nkpts factor.

    Transform every DF pair once, retain signed auxiliary rows, and batch
    conserving pair products. The pair cache spills to HDF5 if needed.
    args:
        mc : KASSCF or KLASSCF object
        mo_cas_kpts : (nk,nao, nact)
    Returns:
        eris_kpts: (nk,nk,nk,nact,nact,nact,nact) array
    """
    mydf = mc._scf.with_df
    kpts = np.asarray(mc._scf.kpts)
    mo_cas_kpts = np.asarray(mo_cas_kpts)
    nkpts, nao, ncas = mo_cas_kpts.shape

    if len(kpts) != nkpts or ncas < 1:
        raise ValueError('Invalid k-point or active-space dimensions')
    
    dtype = np.float64 if gamma_point(kpts) and not np.iscomplexobj(mo_cas_kpts) else np.complex128
    output_bytes = nkpts ** 3 * ncas ** 4 * np.dtype(dtype).itemsize
    available = (mc.max_memory - lib.current_memory()[0]) * 1e6 - output_bytes
    workspace_bytes = max(1e6, available * 0.4)
    cache = _PairCache(max(0, available * 0.4) / 1e6, ncas)
    log = lib.logger.new_logger(mc)
    t1 = (lib.logger.process_clock(), lib.logger.perf_counter())
    try:
        if mydf._cderi is None:
            mydf.build()
        _transform_pairs(mydf, np.asarray(mo_cas_kpts, dtype=complex), kpts, cache, workspace_bytes)
        if kconserv is None:
            kconserv = kpts_helper.get_kconserv(mydf.cell, kpts)
        groups = _transfer_groups(kconserv, cache)
        t1 = log.timer('get_h2cas DF pair transforms', *t1)
        output = np.empty((nkpts,) * 3 + (ncas,) * 4, dtype=dtype)
        all_orbs = (slice(None), slice(None))
        _channel(cache, groups, output, (ncas,) * 4, all_orbs, all_orbs,
                 nkpts, workspace_bytes)
        log.timer('get_h2cas batched DF contraction', *t1)
        return output
    finally:
        cache._finished()


def _joined_pair_factors(*args, **kwargs):
    """As _iter_pair_factors, but yield all auxiliary rows of a pair at once."""
    pairs = _iter_pair_factors(*args, **kwargs)
    for pair, blocks in groupby(pairs, key=lambda item: item[0]):
        blocks = [(block, sign) for _, block, sign in blocks]
        yield (pair, np.concatenate([block for block, _ in blocks]),
               np.concatenate([np.full(len(block), sign) for block, sign in blocks]))


def _fragment_factors(mc, mo_cas_kpts, kconserv, workspace_bytes):
    """Sum active DF factors over the pairs of each momentum transfer.

    A transfer is labelled by k4 as a function of k3, as in _transfer_groups.
    Returns ({transfer: Z[Q,p,q]}, {transfer: sign[Q]}).
    """
    factors, signs = {}, {}
    npairs = 0
    for pair, factor, sign in _joined_pair_factors(
            mc._scf.with_df, mo_cas_kpts, mc._scf.kpts, workspace_bytes):
        transfer = tuple(int(k) for k in kconserv[pair])
        if transfer not in factors:
            factors[transfer], signs[transfer] = factor, sign
        elif np.array_equal(sign, signs[transfer]):
            factors[transfer] += factor
        else:
            raise ValueError('Incompatible DF auxiliary rows/signs for a conserving transfer')
        npairs += 1
    if npairs != len(kconserv)**2:
        raise ValueError('No DF auxiliary factors for some k-point pairs')
    return factors, signs


def _signed_opposite(factors, signs, kconserv, transfer):
    """Factors of the conserving right-hand pairs, times the row signs."""
    opposite = tuple(int(k) for k in kconserv[0, transfer[0]])
    if not np.array_equal(signs[transfer], signs[opposite]):
        raise ValueError('Incompatible DF auxiliary rows/signs for a conserving transfer')
    return factors[opposite] * signs[opposite][:, None, None]


def build_summed_paaa(mc, mo_kpts, ncore, ncas, kconserv=None):
    """Build paaa summed over two momenta, without the nk^3 blocks.

        P[k1][p,x,s,t] = sum_(k2,k3) (p k1, x k2 | s k3, t k4)

    including the periodic 1/nk factor. This is all the orbital gradient of a
    translation-symmetric LAS state needs, because its cumulant blocks do not
    depend on k. Memory is O(nk naux n^2 + nk nmo n^3).

    args:
        mc : KLASSCF object
        mo_kpts : (nk, nao, nmo) orbitals
    Returns:
        (nk, nmo, nact, nact, nact) complex array
    """
    mydf = mc._scf.with_df
    kpts = np.asarray(mc._scf.kpts)
    mo_kpts = np.asarray(mo_kpts, dtype=complex)
    nkpts, _, nmo = mo_kpts.shape
    if len(kpts) != nkpts or not 0 <= ncore < ncore + ncas <= nmo:
        raise ValueError('Invalid k-point or active-space dimensions')
    if mydf._cderi is None:
        mydf.build()
    if kconserv is None:
        kconserv = kpts_helper.get_kconserv(mydf.cell, kpts)
    workspace_bytes = max(1e6, 0.4e6 * (mc.max_memory - lib.current_memory()[0]))
    mo_cas = mo_kpts[:, :, ncore:ncore + ncas]
    factors, signs = _fragment_factors(mc, mo_cas, kconserv, workspace_bytes)
    right = {transfer: _signed_opposite(factors, signs, kconserv, transfer)
             for transfer in factors}

    paaa = np.zeros((nkpts, nmo * ncas, ncas**2), dtype=complex)
    for pair, factor, sign in _joined_pair_factors(
            mydf, mo_kpts, kpts, workspace_bytes, mo_right=mo_cas):
        transfer = tuple(int(k) for k in kconserv[pair])
        # Deliberately no conjugation: PySCF uses Zij.T @ Zkl.
        paaa[pair[0]] += (factor.reshape(-1, nmo * ncas).T
                          @ right[transfer].reshape(-1, ncas**2))
    return paaa.reshape(nkpts, nmo, ncas, ncas, ncas) / nkpts


class _BlockStore:
    """Read-only arrays by key, in RAM up to max_bytes and then on disk.

    Blocks already in RAM stay there. The temporary HDF5 file is created only
    if needed and is removed with this object.
    """

    def __init__(self, max_bytes):
        self.max_bytes = max_bytes
        self.ram_bytes = self.disk_bytes = 0
        self._arrays = {}
        self._file = None

    def __setitem__(self, key, array):
        if key in self._arrays:
            raise KeyError(f'block {key} is already stored')
        if self.ram_bytes + array.nbytes <= self.max_bytes:
            # Copy, so that a view does not keep its larger parent alive.
            self._arrays[key] = np.array(array)
            self.ram_bytes += array.nbytes
            return
        if self._file is None:
            self._file = lib.H5TmpFile()
        name = '_'.join(str(part) for part in key)
        self._arrays[key] = self._file.create_dataset(name, data=array)
        self.disk_bytes += array.nbytes

    def __getitem__(self, key):
        array = self._arrays[key]
        return array if isinstance(array, np.ndarray) else array[()]


class SummedERIs:
    """Momentum-summed ERIs and their derivatives for orbital rotations.

    The cumulant of a translation-symmetric LAS state does not depend on k, so
    its Hessian needs only

        P[k1][p,b,c,d] = sum_(k2,k3) (p k1, b k2 | c k3, d k4)

    (paaa, see build_summed_paaa) and dP under C(k) -> C(k)(1 + kappa(k)).
    The rotation of b needs ppaa summed over k3. The rotations of c and d are
    applied to the DF factors, so papa and paap blocks are never formed.

    Attributes:
        blocks : _BlockStore with one entry per momentum pair of
            ('ppaa', k1, k2) : (nmo, nmo, nact, nact), summed over k3
            ('pa', ki, kj) : L[Q,p,q] with q active
            ('ap', ki, kj) : L[Q,p,q] with p active
        paaa : (nk, nmo, nact, nact, nact), as from build_summed_paaa
        ppaa_diag : (nk, nmo, nact, nact), 'ppaa' for equal p at k1 = k2
        j_pc, k_pc : (nk, nmo, ncore) core terms, as from build_eris
        ppaa_same : (nk, nmo, nact, nact), (p k, p k | c k, d k) not summed

    The blocks take 16 nk^2 (nmo^2 n^2 + 2 naux nmo n) bytes. Those that do not
    fit in mc.max_memory are kept on disk and read in every paaa_derivative.
    The periodic 1/nk factor is included.
    """

    def __init__(self, mc, mo_kpts, ncore, ncas, kconserv=None):
        mydf = mc._scf.with_df
        kpts = np.asarray(mc._scf.kpts)
        mo_kpts = np.asarray(mo_kpts, dtype=complex)
        nkpts, _, nmo = mo_kpts.shape
        if len(kpts) != nkpts or not 0 <= ncore < ncore + ncas <= nmo:
            raise ValueError('Invalid k-point or active-space dimensions')
        if mydf._cderi is None:
            mydf.build()
        if kconserv is None:
            kconserv = kpts_helper.get_kconserv(mydf.cell, kpts)
        self.nkpts, self.nmo, self.ncas = nkpts, nmo, ncas
        self.active = active = slice(ncore, ncore + ncas)
        self.kconserv = kconserv
        self.pairs = list(np.ndindex(nkpts, nkpts))
        self.j_pc = np.zeros((nkpts, nmo, ncore), dtype=complex)
        self.k_pc = np.zeros_like(self.j_pc)
        self.ppaa_same = np.empty((nkpts, nmo, ncas, ncas), dtype=complex)
        self.ppaa_diag = np.empty_like(self.ppaa_same)
        self.paaa = np.zeros((nkpts, nmo, ncas, ncas, ncas), dtype=complex)

        available = max(0.0, 1e6 * (mc.max_memory - lib.current_memory()[0]))
        workspace_bytes = max(1e6, 0.3 * available)
        self.blocks = _BlockStore(0.6 * available)
        factors, self.signs = _fragment_factors(
            mc, mo_kpts[:, :, active], kconserv, workspace_bytes)
        right = {transfer: _signed_opposite(factors, self.signs, kconserv, transfer)
                 for transfer in factors}
        for pair, factor, sign in _joined_pair_factors(
                mydf, mo_kpts, kpts, workspace_bytes):
            # Deliberately no conjugation: PySCF uses Zij.T @ Zkl.
            ppaa = np.tensordot(
                factor, right[self._transfer(pair)], axes=(0, 0)) / nkpts
            self.paaa[pair[0]] += ppaa[:, active]
            self.blocks[('ppaa',) + pair] = ppaa
            self.blocks[('pa',) + pair] = factor[:, :, active]
            self.blocks[('ap',) + pair] = factor[:, active]
            if pair[0] == pair[1]:
                k = pair[0]
                self.j_pc[k], self.k_pc[k] = _core_terms_block(
                    factor, sign, ncore, nkpts)
                self.ppaa_diag[k] = np.einsum('ppcd->pcd', ppaa)
                self.ppaa_same[k] = np.einsum(
                    'Lpp,L,Lcd->pcd', factor, sign, factor[:, active, active],
                    optimize=True) / nkpts
        lib.logger.new_logger(mc).info(
            'k-LASSCF Hessian integrals: %.0f MB in memory, %.0f MB on disk',
            self.blocks.ram_bytes / 1e6, self.blocks.disk_bytes / 1e6)

    def _transfer(self, pair):
        return tuple(int(k) for k in self.kconserv[pair])

    def paaa_derivative(self, kappa):
        """First-order change of paaa for C(k) -> C(k)(1 + kappa(k))."""
        kappa = np.asarray(kappa)
        _check_shape(kappa, (self.nkpts, self.nmo, self.nmo), label='kappa')
        nkpts, nmo, ncas = self.nkpts, self.nmo, self.ncas
        rotated = kappa[:, :, self.active]

        # Bra index p, then ket index b.
        result = np.stack([np.tensordot(k.conj(), p, axes=(0, 0))
                           for k, p in zip(kappa, self.paaa)])
        for k1, k2 in self.pairs:
            result[k1] += np.einsum('pxcd,xb->pbcd', self.blocks['ppaa', k1, k2],
                                    rotated[k2], optimize=True)

        # Indices c (bra) and d (ket): rotate the summed right-hand factors.
        factors = {}
        for pair in self.pairs:
            k3, k4 = pair
            change = rotated[k3].conj().T @ self.blocks['pa', k3, k4]
            change += self.blocks['ap', k3, k4] @ rotated[k4]
            transfer = self._transfer(pair)
            if transfer in factors:
                factors[transfer] += change
            else:
                factors[transfer] = change
        right = {transfer: _signed_opposite(factors, self.signs, self.kconserv, transfer)
                 for transfer in factors}
        for pair in self.pairs:
            change = self.blocks[('pa',) + pair].reshape(-1, nmo * ncas).T @ right[
                self._transfer(pair)].reshape(-1, ncas**2)
            result[pair[0]] += change.reshape(nmo, ncas, ncas, ncas) / nkpts
        return result

    def pair_diagonals(self):
        """Elements with the general orbital p repeated, (nk, nmo, nact, nact).

        papa and paap are (p k, u k2 | p k, v k4) and (p k, u k2 | v k2, p k)
        summed over k2; the _same arrays have only the term k2 = k.
        """
        shape = (self.nkpts, self.nmo, self.ncas, self.ncas)
        out = {name: np.zeros(shape, dtype=complex)
               for name in ('papa', 'papa_same', 'paap', 'paap_same')}
        for pair in self.pairs:
            k, k2 = pair
            transfer = self._transfer(pair)
            left = self.blocks['pa', k, k2] * self.signs[transfer][:, None, None] / self.nkpts
            papa = np.einsum('Lpu,Lpv->puv', left, self.blocks['pa', k, transfer[k]],
                             optimize=True)
            paap = np.einsum('Lpu,Lvp->puv', left, self.blocks['ap', k2, k],
                             optimize=True)
            out['papa'][k] += papa
            out['paap'][k] += paap
            if k == k2:
                out['papa_same'][k], out['paap_same'][k] = papa, paap
        out['ppaa'] = self.ppaa_diag
        out['ppaa_same'] = self.ppaa_same
        return out

    def active_blocks(self):
        """Active-orbital integrals (a k1, b k2 | c k3, d k4) with two labels.

        ppaa : labels (k1, k2), summed over k3
        papa : labels (k1, k3), summed over k2
        paap : labels (k1, k4), summed over k2
        coulomb : (a k, b k | c k', d k'), labels (k, k')
        exchange : (a k, b k' | c k', d k), labels (k, k')

        Each has shape (nk, nk, nact, nact, nact, nact).
        """
        nkpts, npair = self.nkpts, self.ncas**2
        groups = {}
        for pair in self.pairs:
            groups.setdefault(self._transfer(pair), []).append(pair)
        names = ('papa', 'paap', 'coulomb', 'exchange')
        out = {name: np.zeros((nkpts, nkpts, npair, npair), dtype=complex)
               for name in names}
        for transfer, pairs in groups.items():
            left = np.stack([self.blocks[('pa',) + pair][:, self.active]
                             for pair in sorted(pairs)], axis=1)
            left = left.reshape(-1, nkpts * npair)
            sign = self.signs[transfer][:, None, None]
            right = np.stack([sign * self.blocks['pa', k3, k4][:, self.active]
                              for k3, k4 in enumerate(transfer)], axis=1)
            eri = left.T @ right.reshape(-1, nkpts * npair) / nkpts
            eri = eri.reshape(nkpts, npair, nkpts, npair).transpose(0, 2, 1, 3)
            k4 = np.asarray(transfer)
            out['papa'] += eri
            out['paap'][:, k4] += eri
            for k1, k2 in pairs:
                out['exchange'][k1, k2] = eri[k1, k2]
                if k1 == k2:
                    out['coulomb'][k1] = eri[k1]
        shape = (nkpts, nkpts) + (self.ncas,) * 4
        out = {name: value.reshape(shape) for name, value in out.items()}
        out['ppaa'] = np.stack([
            self.blocks[('ppaa',) + pair][self.active, self.active]
            for pair in self.pairs]).reshape(shape)
        return out


def build_fragment_eris(mc, mo_cas_kpts, kconserv=None):
    """Build the Wannier ERIs of one cell without the full active space.

    The Wannier orbitals are Fourier sums of mo_cas_kpts, so the phases of a
    common cell cancel by momentum conservation and every cell gives

        W[p,q,r,s] = nk^-3 sum_t sum_Q sign[Q] Z[t][Q,p,q] Z[-t][Q,r,s]
        Z[t][Q,p,q] = sum_(k1,k2 with transfer t) L[k1,k2][Q,p,q]

    Memory is O(nk naux n^2) for Z and O(n^4) for the result. This equals any
    diagonal cell block of get_h2cas.

    args:
        mc : KLASSCF object
        mo_cas_kpts : (nk, nao, nact) active orbitals
    Returns:
        (nact,)*4 array
    """
    mydf = mc._scf.with_df
    kpts = np.asarray(mc._scf.kpts)
    mo_cas_kpts = np.asarray(mo_cas_kpts)
    nkpts, _, ncas = mo_cas_kpts.shape
    if len(kpts) != nkpts or ncas < 1:
        raise ValueError('Invalid k-point or active-space dimensions')
    if mydf._cderi is None:
        mydf.build()
    if kconserv is None:
        kconserv = kpts_helper.get_kconserv(mydf.cell, kpts)
    workspace_bytes = max(1e6, 0.4e6 * (mc.max_memory - lib.current_memory()[0]))

    factors, signs = _fragment_factors(
        mc, mo_cas_kpts.astype(complex), kconserv, workspace_bytes)
    eri = np.zeros((ncas**2, ncas**2), dtype=complex)
    for transfer, left in factors.items():
        right = _signed_opposite(factors, signs, kconserv, transfer)
        # Deliberately no conjugation: PySCF uses Zij.T @ Zkl.
        eri += left.reshape(-1, ncas**2).T @ right.reshape(-1, ncas**2)
    eri = eri.reshape((ncas,) * 4) / nkpts**3
    if gamma_point(kpts) and not np.iscomplexobj(mo_cas_kpts):
        eri = eri.real
    return eri


def transform_eri_kpts_to_wannier(eri_kpts, mo_phase, kconserv):
    """Transform Bloch active-space ERIs to the Wannier basis.

    Args:
        eri_kpts : (nk,nk,nk,n,n,n,n) array, blocks (k1,k2,k3,a,b,c,d) with
            implicit k4 = kconserv[k1,k2,k3].
        mo_phase : (nk,n,nw) array U[k,a,w].
        kconserv : (nk,nk,nk) integer array.

    Returns:
        (nw,nw,nw,nw) array, no extra normalization:
        W[w,x,y,z] = sum_{k1,k2,k3,a,b,c,d} U*[k1,a,w] U[k2,b,x] U*[k3,c,y]
                     U[k4,d,z] eri_kpts[k1,k2,k3,a,b,c,d]
        i.e. einsum('Aaw,Bbx,Ccy,Ddz,ABCabcd->wxyz', U*, U, U*, U, eri) with
        D fixed by kconserv.

    Cost (N = nk*n): summing block by block is O(nk^7 n^5) (O(nk^7 n^8) for
    the brute-force sum). The transform is linear, so all blocks are first
    scattered into one dense N^4 tensor, then each axis is transformed once
    by a GEMM: O(N^5) = O(nk^5 n^5) time, O(N^4) memory.
    """
    blocks = np.asarray(eri_kpts)
    phase = np.asarray(mo_phase)
    nkpts, ncas, nactive = phase.shape

    _check_shape(blocks, (nkpts,)*3 + (ncas,)*4, label="eri_kpts")

    conservation = np.asarray(kconserv)
    _check_shape(conservation, (nkpts,)*3, label="kconserv")
    if not np.issubdtype(conservation.dtype, np.integer):
        raise ValueError('kconserv must be an integer array')
    
    if np.any(conservation < 0) or np.any(conservation >= nkpts):
        raise ValueError('kconserv contains an invalid momentum index')
    
    nblock = nkpts*ncas
    
    full = np.zeros((nblock,)*4, dtype=np.result_type(blocks, phase))
    
    view = full.reshape((nkpts,ncas)*4).transpose(0,2,4,6,1,3,5,7)
    
    k1, k2, k3 = np.ogrid[:nkpts, :nkpts, :nkpts]
    
    view[k1,k2,k3,conservation] = blocks
    
    matrix = phase.reshape(nblock, nactive)
    for axis, factor in enumerate((matrix.conj().T, matrix.T, matrix.conj().T, matrix.T)):
        full = np.moveaxis(np.tensordot(factor, full, axes=(1, axis)), 0, axis)
    
    return full
