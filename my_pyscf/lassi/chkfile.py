import h5py
from pyscf import lib
from pyscf.lib import H5FileWrap
from mrh.my_pyscf.mcscf import chkfile as las_chkfile

KEYS_CONFIG_LASSI = las_chkfile.KEYS_CONFIG_LASSCF + ['nfrags', 'break_symmetry', 'soc', 'opt', 'mo_coeff']
KEYS_SACONSTR_LASSI = las_chkfile.KEYS_SACONSTR_LASSCF
KEYS_RESULTS_LASSI = ['e_states', 'e_roots', 'si', 's2', 'nelec', 'wfnsym', 'rootsym']

def state_average_env (lsi):
    '''Context in which lsi has a state_average_ method, for the LAS chkfile loaders
    (pyscf.mcscf.las.chkfile), which call mc.state_average_ (**sakwargs). LASSI objects have no
    such method: this one gets the fragment solvers from lsi._las.state_average (**sakwargs).'''
    # TODO: remove this when the LASSI API gets a real state_average_
    def state_average_(**sakwargs):
        las = lsi._las.state_average (**sakwargs)
        lsi.fciboxes = las.fciboxes
        for fcibox, norb, ne in zip (lsi.fciboxes, lsi.ncas_sub, lsi.nelecas_sub):
            for solver in fcibox.fcisolvers:
                solver.norb = norb
                solver.nelec = fcibox._get_nelec (solver, ne)
                solver.check_transformer_cache ()
        lsi.nroots = las.nroots
        lsi.weights = las.weights
        return lsi
    return lib.temporary_env (lsi, state_average_=state_average_)

def load_lsi_(lsi, chkfile=None, method_key='lsi',
              keys_config=KEYS_CONFIG_LASSI,
              keys_saconstr=KEYS_SACONSTR_LASSI,
              keys_results=KEYS_RESULTS_LASSI):
    lsi._las.load_chk (chkfile=chkfile)
    with state_average_env (lsi):
        return las_chkfile.load_las_(lsi, chkfile=chkfile, method_key=method_key,
                                     keys_config=keys_config,
                                     keys_saconstr=keys_saconstr, keys_results=keys_results)

def dump_lsi (lsi, chkfile=None, method_key='lsi', mo_coeff=None, ci=None,
              overwrite_mol=True, keys_config=KEYS_CONFIG_LASSI,
              keys_saconstr=KEYS_SACONSTR_LASSI,
              keys_results=KEYS_RESULTS_LASSI,
              **kwargs):
    lsi._las.dump_chk (chkfile=chkfile)
    return las_chkfile.dump_las (lsi, chkfile=chkfile, method_key=method_key, mo_coeff=mo_coeff,
                                 ci=ci, overwrite_mol=overwrite_mol, keys_config=keys_config,
                                 keys_saconstr=keys_saconstr, keys_results=keys_results, **kwargs)

def clear_o1 (lsi, chkfile=None, key=None):
    if chkfile is None: chkfile = lsi.chkfile
    if key is None: key = '{}/o1'.format (lsi._method_key)

    if bool (chkfile):
        if h5py.is_hdf5(chkfile):
            with H5FileWrap(chkfile, 'r+') as fh5:
                if key in fh5:
                    del (fh5[key])
    return


