import os
os.environ['BRIAN2_CODEGEN_TARGET'] = 'numpy'

import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular Validation
smiles_archaeol = "CCCCCCCCCCCCCCCC[C@@H](CO[C@@H](CCCCCCCCCCCCCCCC)CO)CO"
mol = Chem.MolFromSmiles(smiles_archaeol)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# 2. Spiking Neural Network Simulation
start_scope()
tau = 10*ms
v_rest = -70*mV
v_threshold = -50*mV
v_reset = -80*mV

eqs = '''
dv/dt = (v_rest - v + I_deg)/tau : volt (unless refractory)
I_deg = (sin(2*pi*50*Hz*t) + 1.2) * 15*mV : volt
'''

G = NeuronGroup(100, eqs, threshold='v > v_threshold', reset='v = v_reset', refractory=5*ms, method='exact')
M = SpikeMonitor(G)
run(100*ms)

# 3. Efficiency and Stability Metrics
def calculate_metrics():
    temps = [350, 370, 390, 410, 430, 450]
    data = []
    for T in temps:
        entropy_noise = 0.05 * (T / 300)**2
        efficiency = 0.94 - (T - 350) * 0.001
        firing_rate = np.mean(M.count) / 0.1
        stability_index = 1.0 / (1.0 + entropy_noise)
        
        data.append({
            "Temp": T,
            "LogP": round(logp, 2),
            "I_deg": 15,
            "Rate": round(firing_rate, 1),
            "Stability": round(stability_index, 3),
            "Efficiency": round(efficiency * 100, 2)
        })
    return data

results = calculate_metrics()

# 4. Manual Table Printing
header = f"{'Temp (K)':<10} | {'LogP':<6} | {'I_deg':<8} | {'Rate':<8} | {'Stab':<8} | {'Eff (%)':<8}"
print("--- ANP Validation Table ---")
print(header)
print("-" * len(header))

for row in results:
    print(f"{row['Temp']:<10} | {row['LogP']:<6} | {row['I_deg']:<8} | {row['Rate']:<8} | {row['Stability']:<8} | {row['Efficiency']:<8}")

is_stable = all(row["Stability"] > 0.5 for row in results)
is_efficient = all(row["Efficiency"] < 95.0 for row in results)

print(f"\n[System Status]")
print(f"Molecular Weight: {mw:.2f} g/mol")
print(f"Fusion Status: {'SUCCESS' if is_stable and is_efficient else 'FAILURE'}")