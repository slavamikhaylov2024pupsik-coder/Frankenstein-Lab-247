import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *
from scipy.integrate import odeint

# Configure Brian2 to use numpy codegen to avoid compilation errors in restricted environments
prefs.codegen.target = 'numpy'

# 1. Chemical Property Analysis using RDKit
smiles_list = {
    "PFOA": "C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)O",
    "GenX": "C(C(C(=O)O)(F)F)(F)OC(C(F)(F)F)(F)F",
    "Polystyrene_Frag": "CC(Cc1ccccc1)CC(Cc1ccccc1)C",
    "Ether_Lipid": "COCC(COP(=O)(O)O)OC"
}

chem_data = []
for name, smi in smiles_list.items():
    mol = Chem.MolFromSmiles(smi)
    if mol:
        chem_data.append({
            "Compound": name,
            "MW": round(Descriptors.MolWt(mol), 2),
            "LogP": round(Descriptors.MolLogP(mol), 2),
            "Atoms": mol.GetNumAtoms()
        })
df_chem = pd.DataFrame(chem_data)

# 2. Neural Population Simulation using Brian2
start_scope()
num_neurons = 100
duration = 100 * ms
tau = 12 * ms
eqs = '''
dv/dt = (I_in - v) / tau : 1 (unless refractory)
I_in : 1
'''
group = NeuronGroup(num_neurons, eqs, threshold='v > 0.8', reset='v = 0', refractory=2*ms, method='exact')
group.v = 'rand() * 0.5'
group.I_in = '1.1 + rand() * 0.6'
spikemon = SpikeMonitor(group)
run(duration)

# Calculate average firing rate (Hz)
avg_firing_rate = len(spikemon.t) / (num_neurons * duration / second)

# 3. Degradation Kinetics Simulation using Scipy
def decay_model(C, t, k):
    return -k * C

t_points = np.linspace(0, 120, 12)
k_decay = 0.012  # Rate constant
C0 = 100.0       # Initial concentration
C_t = odeint(decay_model, C0, t_points, args=(k_decay,)).flatten()
efficiency_pct = (1.0 - (C_t / C0)) * 100.0

# 4. Aggregation and Filtering
results_table = []
for i in range(len(t_points)):
    results_table.append({
        "Time_min": round(t_points[i], 1),
        "Conc_mgL": round(C_t[i], 3),
        "Degradation_Eff_%": round(efficiency_pct[i], 2),
        "Neural_Rate_Hz": round(avg_firing_rate, 2),
        "System_Entropy": round(1.58 - 0.004 * t_points[i], 4)
    })

df_results = pd.DataFrame(results_table)
# Constraint: Efficiency must be less than 95%
df_results = df_results[df_results["Degradation_Eff_%"] < 95.0]

# 5. Output Generation
print("=== MOLECULAR DESCRIPTOR SUMMARY ===")
print(df_chem.to_string(index=False))
print("\n=== SIMULATION PERFORMANCE DATA (Efficiency < 95%) ===")
print(df_results.to_string(index=False))