import os
import unittest
from unittest import mock
import numpy
from pyscf import gto, scf, lib
from mrh.tests.gpu.geometry_generator import generator

# get_jk_cached with one host thread per device (set_jk_threads / LIBGPU_JK_THREADS) and the threaded
# mgpu_reduce tree (set_reduce_threads / LIBGPU_REDUCE_THREADS; master LIBGPU_THREADS) must give
# bitwise the same vj/vk as the serial dispatch: each device runs the same kernels on the same
# blocks in the same order either way, and the threaded mgpu_reduce runs the same tree pairs. Multi-
# device runs on the host backend use emulated devices (LIBGPU_HOST_NUM_DEVICES), set before
# libgpu.init. Covered: more blocks than devices (several blocks per device) and fewer; 6, 5 and 3
# active devices (reduction tree with post-level and pre-level odd clean-up steps); J+K, J only,
# K only; nset 1 and 2; dense and factorized K.

NDEV = 6
BLOCKDIMS = (20, 50, 80) # naux 232: 12 blocks (6 active devices), 5, 3

def _cpu_get_jk (dfobj, dm, **kw):
    from pyscf.df import df_jk as pyscf_df_jk
    return pyscf_df_jk.get_jk.__wrapped__(dfobj, numpy.asarray(dm), **kw)

def _tagged_dm (nao, ranks, seed):
    rng = numpy.random.default_rng(seed)
    nmo = max(ranks)
    c = rng.standard_normal((len(ranks), nao, nmo)) / nao**.5
    occ = numpy.zeros((len(ranks), nmo))
    for k, r in enumerate(ranks): occ[k,:r] = rng.uniform(0.1, 2.0, r)
    dm = numpy.einsum('kpi,ki,kqi->kpq', c, occ, c)
    return lib.tag_array(dm, mo_coeff=c, mo_occ=occ)

def setUpModule():
    global gpu, mol, libgpu, env_saved
    env_saved = os.environ.get('LIBGPU_HOST_NUM_DEVICES')
    os.environ['LIBGPU_HOST_NUM_DEVICES'] = str(NDEV)
    from mrh.my_pyscf.gpu import libgpu
    from gpu4mrh import patch_pyscf
    gpu = libgpu.init()
    mol = gto.M(atom=generator(1), basis='6-31g', verbose=0, output='/dev/null')

def tearDownModule():
    global gpu, mol
    libgpu.destroy_device(gpu)
    del gpu, mol
    lib.param.use_gpu = None
    if env_saved is None: os.environ.pop('LIBGPU_HOST_NUM_DEVICES', None)
    else: os.environ['LIBGPU_HOST_NUM_DEVICES'] = env_saved

class KnownValues (unittest.TestCase):

    def _dfobj (self, blockdim):
        from pyscf.df.df import DF
        dfobj = DF(mol)
        dfobj.blockdim = blockdim
        dfobj.use_gpu = gpu
        dfobj.mol.use_gpu = gpu
        dfobj.build()
        return dfobj

    def _get_jk (self, dfobj, dm, threads, **kw):
        '''get_jk with the given dispatch; asserts it went through get_jk_cached'''
        nblk = []
        orig = libgpu.compute_get_jk_cached
        def spy (*args):
            nblk.append(orig(*args))
            return nblk[-1]
        libgpu.set_jk_threads(gpu, threads)
        libgpu.set_reduce_threads(gpu, threads)
        try:
            with mock.patch.object(libgpu, 'compute_get_jk_cached', spy):
                vj, vk = dfobj.get_jk(dm, **kw)
        finally:
            libgpu.set_jk_threads(gpu, 1) # defaults
            libgpu.set_reduce_threads(gpu, 1)
        self.assertTrue(len(nblk) > 0 and min(nblk) > 0)
        return vj, vk

    def test_threads_bitwise (self):
        nao = mol.nao
        rng = numpy.random.default_rng(3)
        dense1 = rng.standard_normal((nao, nao)); dense1 = dense1 + dense1.T
        dense2 = rng.standard_normal((2, nao, nao)); dense2 = dense2 + dense2.transpose(0,2,1)
        dms = {'dense1': dense1, 'dense2': dense2, 'fact2': _tagged_dm(nao, (6, 4), seed=5)}
        nblks = []
        for blockdim in BLOCKDIMS:
            dfobj = self._dfobj(blockdim)
            naux = dfobj.get_naoaux()
            nblk = -(-naux // blockdim)
            nblks.append(nblk)
            dfobj.get_jk(numpy.eye(nao)) # fill the device cache
            for name, dm in dms.items():
                for kw in ({}, {'with_k': False}, {'with_j': False}):
                    with self.subTest(blockdim=blockdim, nblk=nblk, dm=name, kw=kw):
                        vj_ref, vk_ref = _cpu_get_jk(dfobj, dm, **kw)
                        vj0, vk0 = self._get_jk(dfobj, dm, 0, **kw)
                        vj1, vk1 = self._get_jk(dfobj, dm, 1, **kw)
                        if kw.get('with_j', True):
                            self.assertTrue(numpy.array_equal(vj0, vj1))
                            self.assertAlmostEqual(abs(vj1 - vj_ref).max(), 0, 9)
                        if kw.get('with_k', True):
                            self.assertTrue(numpy.array_equal(vk0, vk1))
                            self.assertAlmostEqual(abs(vk1 - vk_ref).max(), 0, 9)
        self.assertEqual(nblks, [12, 5, 3])

if __name__ == "__main__":
    unittest.main()
