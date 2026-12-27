import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import odeint

smiles_str = "CC1=CC2=C(C=C1)NC3=C2C(=C(C=C3)C(=O)OCC(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)O"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

n_steps = 6
concentrations = np.array([10.0, 25.0, 50.0, 100.0, 200.0, 500.0]) # uM
degradation_efficiency = 92.5 * (1.0 - np.exp(-concentrations / 150.0))
adsorption_capacity = 45.3 * np.log(1.0 + concentrations / 10.0)
current_output = 0.5 * concentrations * (1.0 - degradation_efficiency / 100.0)

def model_func(y, t, I_val):
    v = y[0]
    dvdt = (I_val - v) / 10.0
    return [dvdt]

print("Row | Conc_uM | MW_gmol | LogP   | Adsorption_mgg | Degradation_pct | Mean_Voltage")
print("-" * 78)

for i in range(n_steps):
    I_val = current_output[i] / 100.0
    t = np.linspace(0, 100, 1000)
    sol = odeint(model_func, [0.0], t, args=(I_val,))
    mean_v = np.mean(sol[:, 0])
    print(f"{i+1:3d} | {concentrations[i]:7.1f} | {mw:7.2f} | {logp:6.2f} | {adsorption_capacity[i]:14.2f} | {degradation_efficiency[i]:15.2f} | {mean_v:12.4f}")