import unittest
import numpy as np
from pyscf import gto, scf, lib
from mrh.my_pyscf.mcscf import lasscf_sync_o0 as syn

# LASCI tags its AO dms with mo_coeff/mo_occ factors for DF get_jk. Edge cases (CPU, DF):
#  * ncore = 0: the core dm must not carry empty (nao, 0) tags, which crash pyscf's df_jk
#  * caller-supplied casdm1s_sub with negative occupations: pyscf's df_jk silently drops
#    non-positive mo_occ, so such dms must stay untagged

def setUpModule():
    global mol, mf, las
    xyz = '''H 0.0 0.0 0.0
             H 1.0 0.0 0.0
             H 0.2 3.9 0.1
             H 1.159166 4.1 -0.1'''
    mol = gto.M (atom = xyz, basis = '6-31g', output='/dev/null', verbose=0)
    mf = scf.RHF (mol).density_fit ().run ()
    las = syn.LASSCF (mf, (2,2), (2,2), spin_sub=(1,1))
    mo = las.localize_init_guess (((0,1),(2,3)), mf.mo_coeff)
    las.max_cycle_macro = 3
    las.kernel (mo)

def tearDownModule():
    global mol, mf, las
    mol.stdout.close ()
    del mol, mf, las

class KnownValues (unittest.TestCase):

    def test_ncore_zero (self):
        self.assertEqual (las.ncore, 0)
        e = las.states_energy_elec ()
        self.assertTrue (np.all (np.isfinite (e)))
        dm1s = las.make_rdm1s ()
        self.assertTrue (hasattr (dm1s, 'mo_coeff'))
        veff = las.get_veff (dm=dm1s)
        veff_ref = las.get_veff (dm=np.asarray (dm1s))
        self.assertAlmostEqual (abs (veff - veff_ref).max (), 0, 10)

    def test_negative_occupation_untagged (self):
        casdm1s_sub = [d.copy () for d in las.make_casdm1s_sub ()]
        w, v = np.linalg.eigh (casdm1s_sub[0][0])
        w = w - (w.min () + 2.3e-2)
        casdm1s_sub[0][0] = (v * w) @ v.T
        dm1s = las.make_rdm1s (casdm1s_sub=casdm1s_sub)
        self.assertFalse (hasattr (dm1s, 'mo_coeff'))
        veff = las.get_veff (dm=dm1s)
        veff_ref = las.get_veff (dm=np.asarray (dm1s))
        self.assertAlmostEqual (abs (veff - veff_ref).max (), 0, 12)

if __name__ == "__main__":
    unittest.main()
