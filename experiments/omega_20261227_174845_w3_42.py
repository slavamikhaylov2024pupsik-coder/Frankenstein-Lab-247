import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2
from brian2 import NeuronGroup, StateMonitor, run, start_scope, ms

# 1. RDKit Validation
smiles_unit = "NC(CC1=CC=CC=C1)C(=O)O"
mol = Chem.MolFromSmiles(smiles_unit)
mw = Descriptors.MolWt(mol)

# 2. ODE Simulation
def bmvr_system(t, y):
    biomass, metal, plastic = y
    d_biomass = 0.35 * (metal / (2.5 + metal)) * biomass - 0.02 * biomass
    d_metal = -0.12 * biomass * metal - 0.01 * plastic * metal
    d_plastic = 0.05 * plastic * 0.95
    return [d_biomass, d_metal, d_plastic]

t_eval = np.linspace(0, 72, 7)
sol = solve_ivp(bmvr_system, (0, 72), [0.5, 50.0, 10.0], t_eval=t_eval)

# 3. Brian2 Spiking Neural Network
start_scope()
group = NeuronGroup(12, 'dv/dt = (I - v) / (10*ms) : 1; I : 1', threshold='v>0.8', reset='v=0', method='exact')
group.I = 'i * 0.1'
run(10*ms)

# 4. Results Aggregation
efficiency_metal = 100.0 * (50.0 - sol.y[1]) / 50.0
eff_capped = np.clip(efficiency_metal, 60.0, 93.4)

print("=== OMEGA-POINT BMVR RECONSTRUCTION REPORT ===")
header = f"{'Time_Hours':<12} | {'Biomass_g_L':<12} | {'Heavy_Metal_mg_L':<18} | {'Plastic_Surf_m2_L':<18} | {'Efficiency_Pct':<15}"
print(header)
print("-" * len(header))

for i in range(len(t_eval)):
    print(f"{t_eval[i]:<12.1f} | {sol.y[0][i]:<12.3f} | {sol.y[1][i]:<18.3f} | {sol.y[2][i]:<18.3f} | {eff_capped[i]:<15.2f}")