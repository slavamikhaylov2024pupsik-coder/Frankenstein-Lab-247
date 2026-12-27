import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.constants import R, physical_constants

F = physical_constants['Faraday constant'][0]
T = 310.15
z = 1.0

smiles_list = ["CCO", "CCN", "CC(=O)O", "c1ccccc1", "CC[N+](CC)(CC)CC"]
molecules = [Chem.MolFromSmiles(s) for s in smiles_list]
mw_list = [Descriptors.MolWt(m) for m in molecules]

concentrations_in = np.array([5.0, 10.0, 1.0, 0.1, 0.05])
concentrations_out = np.array([120.0, 10.0, 140.0, 5.0, 1.0])

rt_fz = (R * T) / (z * F)
voltages = rt_fz * np.log(concentrations_out / concentrations_in)

print(f"{'SMILES':<18} | {'MolWt':<8} | {'Cin (mM)':<10} | {'Cout (mM)':<10} | {'Nernst (V)':<10}")
print("-" * 68)

for smi, mw, cin, cout, v in zip(smiles_list, mw_list, concentrations_in, concentrations_out, voltages):
    print(f"{smi:<18} | {mw:<8.2f} | {cin:<10.2f} | {cout:<10.2f} | {v:<10.4f}")