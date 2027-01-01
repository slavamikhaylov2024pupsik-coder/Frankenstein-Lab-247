import numpy as np
from brian2 import *
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_degradation_cycle(degradation_rate):
    E_in = 1.0
    efficiency = 0.92
    E_out = E_in * np.exp(-degradation_rate) * efficiency
    return E_out, efficiency

start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v + 0.1) + I)/tau : 1
I : 1
'''
G = NeuronGroup(1, eqs, threshold='v > 0.5', reset='v = 0', method='euler')
mon = SpikeMonitor(G)

results = []
rates = np.linspace(0.1, 0.6, 6)
for i, rate in enumerate(rates):
    energy, eff = simulate_degradation_cycle(rate)
    G.I = energy * 10
    run(50*ms)
    
    status_val = "Operational" if energy > 0.5 else "Degraded"
    
    results.append({
        "Step": int(i + 1),
        "Degradation": round(float(rate), 2),
        "Energy_Out": round(float(energy), 4),
        "Efficiency": round(float(eff), 2),
        "Spike_Count": int(mon.num_spikes),
        "Entropy_Loss": round(float(1 - energy), 4),
        "System_State": status_val
    })

df = pd.DataFrame(results)
print(df.to_string(index=False))

mol = Chem.MolFromSmiles("CC(O)C(=O)O")
if mol:
    mw = Descriptors.MolWt(mol)
    print(f"\nMolecular Validation Metric (MW): {mw:.2f}")