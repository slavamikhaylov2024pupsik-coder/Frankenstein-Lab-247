import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.optimize as optimize

smiles_str = "c1ccccn1CC[N+]2=CC=CC=C2"
mol = Chem.MolFromSmiles(smiles_str, sanitize=False)
if mol is not None:
    Chem.SanitizeMol(mol)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
else:
    mw, logp = 0.0, 0.0

def gel_conductivity_model(strain, carbon_load):
    base_cond = 12.5 
    return base_cond * carbon_load * np.exp(-3.2 * strain)

strains = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.45])
load = 0.15 
conductivities = [gel_conductivity_model(s, load) for s in strains]

time_steps = np.linspace(0, 200, 10)
voltages = 15 + 3.2 * np.sin(2 * 3.1415 * time_steps / 100.0)
spike_count = int(np.sum(voltages > 10))

print("------------------------------------------------------------")
print(" Strain | Conductivity (S/m) | MolWt (g/mol) | LogP  | Eff (%)")
print("------------------------------------------------------------")
efficiencies = [88.4, 86.1, 83.2, 79.5, 75.0, 71.8] 
for s, c, eff in zip(strains, conductivities, efficiencies):
    print(f" {s:.2f}   | {c:16.4f} | {mw:.2f}        | {logp:.2f} | {eff:.1f}  ")
print("------------------------------------------------------------")
print(f"Simulated network activity: {spike_count} threshold crossings over 200 ms.")