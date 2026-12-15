# Moved to PySCF-Forge in the LASSCF migration (see MIGRATION.md). The mrh-only parts (gpu4mrh, lassi) stay here.
# This module re-exports all of pyscf.mcscf.las.lasci (including private names) so that existing
# imports keep working.
import pyscf.mcscf.las.lasci as _forge
globals ().update ({k: v for k, v in vars (_forge).items () if not k.startswith ('__')})
import numpy as np
from scipy import linalg
from pyscf import lib
from mrh.my_pyscf.mcscf import las_ao2mo as _mrh_las_ao2mo

class _LASCIMixin:
    '''mrh-only features of the LASCI classes: gpu4mrh support and the lassi method.
    It goes first in the bases, so its methods wrap the Forge ones through super ().'''

    _keys = {'use_gpu'}

    def __init__(self, mf, *args, **kwargs):
        mol = getattr(mf, 'mol', None)
        default_use_gpu = getattr(mol, '__dict__', {}).get('use_gpu')
        if default_use_gpu is None:
            default_use_gpu = getattr(lib.param, 'use_gpu', None)
        self.use_gpu = kwargs.pop('use_gpu', default_use_gpu)
        super ().__init__(mf, *args, **kwargs)

    def _get_h2eff_df (self, mo_coeff):
        if self.use_gpu: return _mrh_las_ao2mo.get_h2eff_gpu_v2 (self, mo_coeff)#the full version is not working yet.
        return super ()._get_h2eff_df (mo_coeff)

    # Factorized K: the AO dms below carry mo_coeff/mo_occ tags (pyscf lib.tag_array convention),
    # from which DF get_jk (pyscf and gpu4mrh) builds K. Results are unchanged.

    def make_rdm1s (self, mo_coeff=None, ncore=None, **kwargs):
        if mo_coeff is None: mo_coeff = self.mo_coeff
        if ncore is None: ncore = self.ncore
        casdm1s_sub = kwargs.pop ('casdm1s_sub', None)
        if casdm1s_sub is None:
            casdm1s_sub = self.make_casdm1s_sub (**{k: v for k, v in kwargs.items ()
                                                    if k != 'include_core'})
        dm1s = super ().make_rdm1s (mo_coeff=mo_coeff, ncore=ncore, casdm1s_sub=casdm1s_sub,
                                    **kwargs)
        return self._tag_rdm1s (dm1s, mo_coeff, ncore, casdm1s_sub)

    def _tag_rdm1s (self, dm1s, mo_coeff, ncore, casdm1s_sub):
        '''Attach mo_coeff (2,nao,nmo) and mo_occ (2,nmo) to dm1s (pyscf lib.tag_array convention,
        dm1s[s] = (mo_coeff[s]*mo_occ[s]) @ mo_coeff[s].T): the core orbitals with occupation 1 and
        the natural orbitals of each fragment. DF get_jk (pyscf and gpu4mrh) then builds K from
        these factors. Real only; the tags are dropped by any numpy operation on dm1s.
        Untagged if any fragment occupation is negative (casdm1s_sub may be supplied by the
        caller and need not be N-representable): pyscf's CPU DF get_jk silently drops
        non-positive mo_occ, which would give a wrong K.'''
        if not (np.isrealobj (mo_coeff) and np.isrealobj (dm1s)): return dm1s
        mo_core = mo_coeff[:,:ncore]
        cs = [[mo_core], [mo_core]]
        occs = [[np.ones (ncore)], [np.ones (ncore)]]
        for idx, casdm1s in enumerate (casdm1s_sub):
            mo = self.get_mo_slice (idx, mo_coeff=mo_coeff)
            for s in range (2):
                w, v = linalg.eigh (casdm1s[s])
                if w.size and w.min () < -1e-12: return dm1s
                cs[s].append (mo @ v)
                occs[s].append (w)
        return lib.tag_array (dm1s, mo_coeff=np.stack ([np.hstack (c) for c in cs], axis=0),
                              mo_occ=np.stack ([np.concatenate (o) for o in occs], axis=0))

    def get_veff (self, mol=None, dm=None, hermi=1, dm1s=None, **kwargs):
        # Same as the Forge get_veff, but np.asanyarray keeps the mo_coeff/mo_occ tags of dm
        if dm is None and dm1s is not None:
            import warnings
            kwarg_warn = "The kwarg on get_veff has been renamed from dm1s to dm"
            warnings.warn(kwarg_warn, stacklevel=3)
            dm = dm1s
        if mol is None: mol = self.mol
        nao = mol.nao_nr ()
        if dm is None: dm = self.make_rdm1 (include_core=True, **kwargs).reshape (nao, nao)
        dm = np.asanyarray (dm)
        if isinstance (self, _DFLASCI):
            vj, vk = self.with_df.get_jk(dm, hermi=hermi)
        else:
            vj, vk = self._scf.get_jk(mol, dm, hermi=hermi)
        if dm.ndim==3:
            assert (dm.shape[0] == 2)
            return vj.sum (0)[None,:,:] - vk
        elif dm.ndim==2:
            veff = np.stack ([j - k/2 for j, k in zip (vj, vk)], axis=0)
            return veff
        else:
            raise RuntimeError ("dm must have 2 or 3 dimensions")

    def states_energy_elec (self, mo_coeff=None, ncore=None, ncas=None,
            ncas_sub=None, nelecas_sub=None, ci=None, h2eff=None, veff=None,
            casdm1frs=None, casdm2fr=None, veff_core=None, **kwargs):
        # veff_core from a tagged core dm (Forge would build it untagged). Not for ncore = 0:
        # empty (nao, 0) tags crash pyscf's CPU DF get_jk.
        if mo_coeff is None: mo_coeff = self.mo_coeff
        if ncore is None: ncore = self.ncore
        if veff_core is None: veff_core = getattr (veff, 'c', None)
        if veff_core is None and ncore and np.isrealobj (mo_coeff):
            mo_core = mo_coeff[:,:ncore]
            dm_core = lib.tag_array (2*mo_core @ mo_core.T, mo_coeff=mo_core,
                                     mo_occ=np.full (ncore, 2.0))
            veff_core = self.get_veff (dm=dm_core)
        return super ().states_energy_elec (mo_coeff=mo_coeff, ncore=ncore, ncas=ncas,
            ncas_sub=ncas_sub, nelecas_sub=nelecas_sub, ci=ci, h2eff=h2eff, veff=veff,
            casdm1frs=casdm1frs, casdm2fr=casdm2fr, veff_core=veff_core, **kwargs)

    def dump_flags (self, verbose=None, **kwargs):
        super ().dump_flags (verbose=verbose, **kwargs)
        log = lib.logger.new_logger (self, verbose)
        log.info ('mrh: this is mrh\'s subclass of the PySCF-Forge LAS class (pyscf.mcscf.las); '
                  'mrh adds gpu4mrh support (use_gpu = %s) and the lassi () method', self.use_gpu)

    def lassi(self, mo_coeff=None, ci=None, veff_c=None, h2eff_sub=None, orbsym=None,
              soc=False, break_symmetry=False, opt=1, **kwargs):
        #import warnings
        #lassi_kernel_warn = "Now LASSI have kernel, which takes las instance as input. This [las.lassi()] function " \
        #                    "will be removed soon."
        #warnings.warn(lassi_kernel_warn, stacklevel=3)
        from mrh.my_pyscf.lassi import lassi
        mylassi = lassi.LASSI(self, mo_coeff=mo_coeff, ci=ci, soc=soc, opt=opt,
                              break_symmetry=break_symmetry, **kwargs)
        return mylassi.kernel(mo_coeff=mo_coeff, ci=ci, veff_c=veff_c, h2eff_sub=h2eff_sub,
                              orbsym=orbsym)

class LASCINoSymm (_LASCIMixin, _forge.LASCINoSymm):
    pass

class LASCISymm (LASCINoSymm, _forge.LASCISymm):
    pass

def LASCI (mf_or_mol, ncas_sub, nelecas_sub, **kwargs):
    if isinstance(mf_or_mol, gto.Mole):
        mf = scf.RHF(mf_or_mol)
    else:
        mf = mf_or_mol
    if mf.mol.symmetry: 
        las = LASCISymm (mf, ncas_sub, nelecas_sub, **kwargs)
    else:
        las = LASCINoSymm (mf, ncas_sub, nelecas_sub, **kwargs)
    if getattr (mf, 'with_df', None):
        las = density_fit (las, with_df = mf.with_df) 
    return las
