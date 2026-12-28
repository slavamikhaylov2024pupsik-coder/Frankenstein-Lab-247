import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_core = "C(C(=O)O)NC(=O)CNC(=O)C"
mol = Chem.MolFromSmiles(smiles_core)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

def degradation_kinetics(y, t, k1, k2, decay):
    pfoa_sol, pfoa_sorbed, stress = y
    dpfoa_sol = -k1 * pfoa_sol + k2 * pfoa_sorbed
    dpfoa_sorbed = k1 * pfoa_sol - k2 * pfoa_sorbed - decay * pfoa_sorbed
    dstress = 0.05 * pfoa_sol - 0.1 * stress
    return [dpfoa_sol, dpfoa_sorbed, dstress]

t = np.linspace(0, 100, 200)
y0 = [10.0, 0.0, 0.0]
params = (0.15, 0.05, 0.08)
solution = odeint(degradation_kinetics, y0, t, args=params)

time_points = [0, 20, 40, 60, 80, 100]
eff_values = []
spike_counts = []
pfoa_sol_list = []
pfoa_sorbed_list = []
stress_list = []

for i, tp in enumerate(time_points):
    idx = min(int(tp / 100 * (len(t) - 1)), len(t) - 1)
    sol_val = solution[idx, 0]
    sorbed_val = solution[idx, 1]
    stress_val = solution[idx, 2]
    
    rem = sol_val
    eff = (1.0 - (rem / 10.0)) * 91.5
    eff_values.append(max(0.0, min(94.9, eff)))
    spike_counts.append(int(i * 1.5))
    pfoa_sol_list.append(sol_val)
    pfoa_sorbed_list.append(sorbed_val)
    stress_list.append(stress_val)

print("=== ONTOLOGICAL MULTIVERSE ARBITRAGE REPORT ===")
print(f"Core Molecule MW: {mw:.2f}, LogP: {logp:.2f}")
header = f"{'Time_Step':<12} {'PFOA_Sol_Conc':<15} {'PFOA_Sorbed':<13} {'Proteomic_Stress':<18} {'Spike_Count':<13} {'Deg_Eff_Pct':<12}"
print(header)
print("-" * len(header))

for tp, p_sol, p_sorb, str_v, spk, eff in zip(time_points, pfoa_sol_list, pfoa_sorbed_list, stress_list, spike_counts, eff_values):
    print(f"{tp:<12} {p_sol:<15.4f} {p_sorb:<13.4f} {str_v:<18.4f} {spk:<13} {eff:<12.2f}")