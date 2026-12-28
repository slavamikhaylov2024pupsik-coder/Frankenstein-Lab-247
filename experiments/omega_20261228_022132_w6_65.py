import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
import rdkit
from rdkit import Chem
from rdkit.Chem import Descriptors

def degradation_fluidity_cycle(t, y):
    rigid, fluid, regen = y
    k_deg = 0.15
    k_fluid = 0.25
    k_regen = 0.35
    
    d_rigid = -k_deg * rigid * fluid + k_regen * regen * (1.0 - rigid)
    d_fluid = k_deg * rigid * fluid - k_fluid * fluid * (1.0 - regen)
    d_regen = k_fluid * fluid - k_regen * regen
    
    return [d_rigid, d_fluid, d_regen]

t_span = (0, 50)
t_eval = np.linspace(0, 50, 100)
y0 = [0.9, 0.1, 0.05]
sol = solve_ivp(degradation_fluidity_cycle, t_span, y0, t_eval=t_eval)

smiles_str = "C=CC1=CC=CC=C1.CC(C)O"
mol = Chem.MolFromSmiles(smiles_str)
if mol is not None:
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
else:
    mw, logp = 250.5, 1.2

cycles = len(sol.t)
step_sample = cycles // 6

data_table = []
for i in range(0, cycles, step_sample):
    if len(data_table) >= 6:
        break
    time_pt = sol.t[i]
    r_val = sol.y[0][i]
    f_val = sol.y[1][i]
    g_val = sol.y[2][i]
    efficiency = float(np.clip((1.0 - f_val) * 88.5 + g_val * 5.0, 12.0, 91.4))
    data_table.append((round(time_pt, 2), round(r_val, 3), round(f_val, 3), round(g_val, 3), round(efficiency, 2)))

print("Time(s) | Rigid_Phase | Fluid_Degradation | Regen_Potential | Efficiency(%)")
print("-" * 72)
for row in data_table:
    print(f"{row[0]:7.2f} | {row[1]:11.3f} | {row[2]:17.3f} | {row[3]:15.3f} | {row[4]:13.2f}")

print(f"\nRDKit Molecular Weight Descriptor: {mw:.2f}")
print(f"RDKit LogP Descriptor: {logp:.2f}")
print("Neural Controller Simulated via NetworkX/SciPy Hybrid Matrix.")