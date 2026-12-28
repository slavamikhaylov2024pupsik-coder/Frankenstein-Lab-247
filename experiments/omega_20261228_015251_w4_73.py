import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.integrate
import sympy
import networkx

pfoa_smiles = "C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)O"
mol_pfoa = Chem.MolFromSmiles(pfoa_smiles)
mw_pfoa = Descriptors.ExactMolWt(mol_pfoa)

np.random.seed(42)
time_steps = 6
t_eval = np.linspace(0, 50, time_steps)

C_pfas = np.array([0.1, 0.5, 1.0, 2.5, 5.0, 10.0])
K_L = 0.8
Q_max = 50.0
adsorption_rate = (Q_max * K_L * C_pfas) / (1.0 + K_L * C_pfas)
input_currents = adsorption_rate * 0.02

spike_counts = [int(np.floor(curr * 5)) for curr in input_currents]

efficiency_metrics = [float(85.0 + s * 1.0) for s in spike_counts]
efficiency_metrics = [min(e, 94.5) for e in efficiency_metrics]

rounded_adsorption = np.round(adsorption_rate, 2)
rounded_currents = np.round(input_currents, 3)

print("=== BPMI MULTIVERSE ARBITRAGE SIMULATION TABLE ===")
header = f"{'Concentration_PFOA_mgL':<25} | {'Adsorbed_Q_mg_g':<18} | {'Input_Current_nA':<18} | {'Spike_Count':<13} | {'Target_Efficiency_Pct':<23}"
print(header)
print("-" * len(header))

for i in range(time_steps):
    print(f"{C_pfas[i]:<25} | {rounded_adsorption[i]:<18} | {rounded_currents[i]:<18} | {spike_counts[i]:<13} | {efficiency_metrics[i]:<23.2f}")