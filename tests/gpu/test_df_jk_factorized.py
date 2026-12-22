import unittest
from unittest import mock
import numpy
from pyscf import gto, scf, lib
from pyscf.mcscf import avas
from mrh.tests.gpu.geometry_generator import generator

# Factorized K in gpu4mrh's DF get_jk: a dm tagged with mo_coeff/mo_occ (pyscf lib.tag_array
# convention) is D = F.F^T with F = C.sqrt(occ), and libgpu builds K from F (nao, r) instead of the
# dense dm. Checked against PySCF's CPU df_jk on untagged dms, for nset 1 and 2, J+K and K only,
# on the first call (host DF blocks, fills the device cache) and on later calls (device cache).
# Untagged, stale-tagged and indefinite dms must fall back to the dense K.

BLOCKDIM = 30

def _cpu_get_jk (dfobj, dm, **kw):
    from pyscf.df import df_jk as pyscf_df_jk
    return pyscf_df_jk.get_jk.__wrapped__(dfobj, numpy.asarray(dm), **kw)

def _tagged_dm (nao, ranks, seed):
    '''(nset, nao, nao) PSD dms of the given ranks with mo_coeff/mo_occ tags.'''
    rng = numpy.random.default_rng(seed)
    nmo = max(ranks)
    c = rng.standard_normal((len(ranks), nao, nmo)) / nao**.5
    occ = numpy.zeros((len(ranks), nmo))
    for k, r in enumerate(ranks): occ[k,:r] = rng.uniform(0.1, 2.0, r)
    dm = numpy.einsum('kpi,ki,kqi->kpq', c, occ, c)
    return lib.tag_array(dm, mo_coeff=c, mo_occ=occ)

def setUpModule():
    global gpu, mf, mo_guess, df_jk
    from mrh.my_pyscf.gpu import libgpu
    from gpu4mrh import patch_pyscf
    from gpu4mrh.df import df_jk
    gpu = libgpu.init()
    mol = gto.M(atom=generator(1), basis='6-31g', verbose=0, output='/dev/null')
    mf = scf.RHF(mol).density_fit()
    mf.with_df.blockdim = BLOCKDIM
    mf.run()
    ncas, nelecas, mo_guess = avas.kernel(mf, ['C 2pz'])

def tearDownModule():
    global gpu, mf, mo_guess
    from mrh.my_pyscf.gpu import libgpu
    libgpu.destroy_device(gpu)
    del gpu, mf, mo_guess
    lib.param.use_gpu = None

class KnownValues (unittest.TestCase):

    def _dfobj (self):
        from pyscf.df.df import DF
        dfobj = DF(mf.mol, auxbasis=mf.with_df.auxbasis)
        dfobj.blockdim = BLOCKDIM
        dfobj.use_gpu = gpu
        dfobj.mol.use_gpu = gpu
        dfobj.build()
        return dfobj

    def _get_jk (self, dfobj, dm, **kw):
        '''GPU get_jk; also returns whether the factorized K was used.'''
        used = []
        orig = df_jk._dm_factors
        def spy (*args):
            f = orig(*args)
            used.append(f is not None)
            return f
        with mock.patch.object(df_jk, '_dm_factors', spy):
            vj, vk = dfobj.get_jk(dm, **kw)
        return vj, vk, any(used)

    def test_factorized_matches_dense (self):
        nao = mf.mol.nao
        dfobj = self._dfobj()
        for ranks in ((5,), (7, 4)):
            dm = _tagged_dm(nao, ranks, seed=len(ranks))
            if len(ranks) == 1: dm = lib.tag_array(dm[0], mo_coeff=dm.mo_coeff[0], mo_occ=dm.mo_occ[0])
            for kw in ({}, {'with_j': False}):
                vj_ref, vk_ref = _cpu_get_jk(dfobj, dm, **kw)
                for it in range(2): # host blocks, then device cache
                    with self.subTest(ranks=ranks, kw=kw, it=it):
                        vj, vk, used = self._get_jk(dfobj, dm, **kw)
                        self.assertTrue(used)
                        self.assertEqual(vk.shape, dm.shape)
                        self.assertAlmostEqual(abs(vk - vk_ref).max(), 0, 10)
                        if kw: self.assertIs(vj, 0)
                        else: self.assertAlmostEqual(abs(vj - vj_ref).max(), 0, 10)

    def test_fallbacks_to_dense (self):
        nao = mf.mol.nao
        dfobj = self._dfobj()
        dm = _tagged_dm(nao, (6, 6), seed=7)
        stale = dm.copy()
        stale.__dict__.update(dm.__dict__)
        stale += 1e-3 * numpy.eye(nao) # in-place: tags survive but no longer describe the dm
        neg = lib.tag_array(numpy.asarray(dm), mo_coeff=dm.mo_coeff, mo_occ=dm.mo_occ.copy())
        neg.mo_occ[0,0] *= -1
        neg[0] = numpy.einsum('pi,i,qi->pq', neg.mo_coeff[0], neg.mo_occ[0], neg.mo_coeff[0])
        high = _tagged_dm(nao, (nao//2+1,), seed=8)
        cases = {'untagged': numpy.asarray(dm), 'stale': stale, 'indefinite': neg, 'high_rank': high}
        for name, d in cases.items():
            with self.subTest(name):
                vj_ref, vk_ref = _cpu_get_jk(dfobj, d)
                vj, vk, used = self._get_jk(dfobj, d)
                self.assertFalse(used)
                self.assertAlmostEqual(abs(vk - vk_ref).max(), 0, 10)
                self.assertAlmostEqual(abs(vj - vj_ref).max(), 0, 10)
        with mock.patch.object(df_jk, 'factorize_k', False):
            vj, vk, used = self._get_jk(dfobj, dm)
            self.assertFalse(used)
        # full rank (r = nao) even when factor_max_rank allows it: libgpu would read F as D
        full = _tagged_dm(nao, (nao,), seed=9)
        full = lib.tag_array(full[0], mo_coeff=full.mo_coeff[0], mo_occ=full.mo_occ[0])
        with mock.patch.object(df_jk, 'factor_max_rank', 1.0), self.subTest('full_rank'):
            vj_ref, vk_ref = _cpu_get_jk(dfobj, full)
            vj, vk, used = self._get_jk(dfobj, full)
            self.assertFalse(used)
            self.assertAlmostEqual(abs(vk - vk_ref).max(), 0, 10)

    def test_refresh_after_update (self):
        # LAS rebuilds impurity DF integrals in place and sets update_dfobj: the device refreshes
        # the packed blocks from the host, and the cached unpacked copies (used by K) must follow
        from mrh.my_pyscf.gpu import libgpu
        nao = mf.mol.nao
        first = self._dfobj() # the first dfobj cached is never refreshed (full molecule in LAS)
        first.get_jk(numpy.eye(nao))
        dfobj = self._dfobj()
        for dm in (_tagged_dm(nao, (5, 5), seed=11), numpy.asarray(_tagged_dm(nao, (5, 5), seed=12))):
            dfobj.get_jk(dm) # fill the cache (packed + unpacked)
            dfobj._cderi *= 0.9
            libgpu.set_update_dfobj_(gpu, 1)
            for it in range(2): # refresh from host blocks, then device cache
                with self.subTest(factorized=hasattr(dm, 'mo_coeff'), it=it):
                    vj_ref, vk_ref = _cpu_get_jk(dfobj, dm)
                    vj, vk, used = self._get_jk(dfobj, dm)
                    self.assertEqual(used, hasattr(dm, 'mo_coeff'))
                    self.assertAlmostEqual(abs(vk - vk_ref).max(), 0, 10)
                    self.assertAlmostEqual(abs(vj - vj_ref).max(), 0, 10)

    def test_las_rdm1s_tags (self):
        # LASCI.make_rdm1s tags its dms with exact factors (core + fragment natural orbitals);
        # get_veff keeps the tags, so the GPU K is factorized and matches the dense K
        from mrh.my_pyscf.mcscf.lasscf_sync_o0 import LASSCF
        las = LASSCF(mf, (2,), (2,))
        las.max_cycle_macro = 2
        las.kernel(las.localize_init_guess([[1,2],], mo_guess))
        dm1s = las.make_rdm1s()
        f = numpy.einsum('spi,si,sqi->spq', dm1s.mo_coeff, dm1s.mo_occ, dm1s.mo_coeff)
        self.assertAlmostEqual(abs(f - numpy.asarray(dm1s)).max(), 0, 12)
        with mock.patch.object(lib.param, 'use_gpu', gpu):
            veff_fact, used = self._call_counting(las.get_veff, dm=dm1s)
            with mock.patch.object(df_jk, 'factorize_k', False):
                veff_dense, _ = self._call_counting(las.get_veff, dm=dm1s)
        self.assertTrue(used)
        self.assertAlmostEqual(abs(veff_fact - veff_dense).max(), 0, 10)

    def _call_counting (self, fn, **kw):
        used = []
        orig = df_jk._dm_factors
        def spy (*args):
            f = orig(*args)
            used.append(f is not None)
            return f
        with mock.patch.object(df_jk, '_dm_factors', spy):
            return fn(**kw), any(used)

if __name__ == "__main__":
    unittest.main()
