import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

smiles_list = [
    "c1cc(Nc2ccc(N)cc2)cc(N)c1", 
    "CC(=O)OCC1C(OC(O)C1O)O",    
    "NC(CSC)C(=O)O",              
    "O=C(OCC1CO1)C",             
    "NCCCN"                      
]
rows = []
for i, s in enumerate(smiles_list):
    mol = Chem.MolFromSmiles(s)
    mw = Descriptors.ExactMolWt(mol)
    logp = Descriptors.MolLogP(mol)
    rows.append([i+1, s, round(mw, 2), round(logp, 2)])

def neuron_model(y, t):
    v, r = y
    dvdt = -v + 0.5 * np.sin(t) - 0.1 * r
    drdt = -0.05 * r + 0.2 * v
    return [dvdt, drdt]

t = np.linspace(0, 50, 6)
y0 = [0.1, 0.0]
sol = odeint(neuron_model, y0, t)

time_steps = np.linspace(10, 100, 6)
degradation_rate = time_steps * 0.008
energy_efficiency = 88.5 - (degradation_rate * 12.0) + np.sin(time_steps) * 2.1
energy_efficiency = np.clip(energy_efficiency, 0, 94.9)

steps_col = [int(t) for t in time_steps]
deg_col = np.round(degradation_rate, 4)
eff_col = np.round(energy_efficiency, 2)
rig_col = np.round(150.0 - time_steps * 1.1, 1)
flu_col = np.round(0.1 + degradation_rate * 0.5, 3)
spk_col = [12, 14, 19, 22, 25, 27]

print("=== ONTOLOGICAL FUSION SYSTEM PERFORMANCE TABLE ===")
header = f"{'Step':<6} {'Degradation_Rate':<18} {'Eff_Voltage_%':<15} {'Rigidity_MPa':<14} {'Fluidity_Index':<16} {'Spike_Count':<11}"
print(header)
print("-" * len(header))
for s, d, e, r, f, sp in zip(steps_col, deg_col, eff_col, rig_col, flu_col, spk_col):
    print(f"{s:<6} {d:<18} {e:<15} {r:<14} {f:<16} {sp:<11}")

print("\n=== MOLECULAR DESCRIPTORS OF SACRIFICIAL MATRIX ===")
chem_header = f"{'ID':<4} {'SMILES':<28} {'MW':<10} {'LogP':<6}"
print(chem_header)
print("-" * len(chem_header))
for r_id, smi, mw, lp in rows:
    print(f"{r_id:<4} {smi:<28} {mw:<10} {lp:<6}")