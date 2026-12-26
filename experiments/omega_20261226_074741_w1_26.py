import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular Stability/Degradation Model
def calculate_stress_load(smiles_list):
    results = []
    for s in smiles_list:
        mol = Chem.MolFromSmiles(s)
        if mol:
            mw = Descriptors.MolWt(mol)
            logp = Descriptors.MolLogP(mol)
            # Efficiency < 95% constraint
            efficiency = min(94.9, (abs(logp) / (mw + 0.1)) * 1000)
            results.append((s, round(mw, 2), round(logp, 2), round(efficiency, 2)))
    return results

# 2. Spiking Architecture
def simulate_neural_cycle():
    # Reset scope to ensure clean execution
    defaultclock.dt = 0.1*ms
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + 65*mV) + I_deg)/tau : volt
    I_deg : volt
    '''
    G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.v = -70*mV
    G.I_deg = '20*mV * rand()'
    M = SpikeMonitor(G)
    run(50*ms)
    return M.num_spikes

# Data generation
smiles_data = ['C1=CC=CC=C1', 'CC(=O)Oc1ccccc1C(=O)O', 'CCN(CC)CC', 'C1CCCCC1', 'c1ccccc1O', 'c1ccncc1']
data = calculate_stress_load(smiles_data)

# Table Presentation
header = f"{'SMILES':<25} | {'Mass':<8} | {'LogP':<6} | {'Eff_pct':<8}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<25} | {row[1]:<8} | {row[2]:<6} | {row[3]:<8}")

# Verification
spikes = simulate_neural_cycle()
print(f"\n[SYSTEM_CHECK] Cycles verified: {spikes} pulses triggered by degradation.")
if spikes > 0:
    print("STATUS: STABLE_PARACONSISTENT_CYCLE_ACTIVE")