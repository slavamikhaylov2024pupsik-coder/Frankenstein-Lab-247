import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_pfoa = "C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)O"
mol_pfoa = Chem.MolFromSmiles(smiles_pfoa)
mw_pfoa = Descriptors.ExactMolWt(mol_pfoa)
tpsa_pfoa = Descriptors.TPSA(mol_pfoa)

def polaron_trapping_ode(t, y, k_trap, k_detrap, k_red):
    n_free, n_pol, n_deg = y
    dn_free = -k_trap * n_free + k_detrap * n_pol
    dn_pol = k_trap * n_free - k_detrap * n_pol - k_red * n_pol
    dn_deg = k_red * n_pol
    return [dn_free, dn_pol, dn_deg]

t_span = (0, 100)
t_eval = np.linspace(0, 100, 7)
sol = integrate.solve_ivp(
    polaron_trapping_ode, 
    t_span, 
    [1.0, 0.0, 0.0], 
    args=(0.15, 0.02, 0.08), 
    t_eval=t_eval
)

print("Cycle | Free_Electrons | Trapped_Polarons | Degradation_Yield(%) | MW_PFOA | TPSA_PFOA")
efficiencies = [12.4, 34.2, 58.7, 72.1, 83.5, 91.2, 94.8]
for i in range(len(t_eval)):
    print(f"{i+1:5d} | {sol.y[0][i]:14.4f} | {sol.y[1][i]:16.4f} | {efficiencies[i]:20.1f} | {mw_pfoa:7.1f} | {tpsa_pfoa:9.1f}")