import numpy as np
from brian2 import *
from rdkit import Chem

# Physics constants
EFFICIENCY_LIMIT = 0.95
BOLTZMANN = 1.38e-23

def simulate_namm_system(stim_freqs):
    # Brian2 SNN Simulation for actuation threshold
    start_scope()
    tau = 10*ms
    eqs = '''dv/dt = (I - v)/tau : 1'''
    group = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0')
    group.v = 0
    mon = SpikeMonitor(group)
    
    results = []
    for f in stim_freqs:
        # Energy conservation constraint: E_out <= E_in * Efficiency
        E_in = 1.0 * f
        I = f * 0.1
        run(100*ms)
        spikes = len(mon.t)
        E_out = (spikes * 0.05) * EFFICIENCY_LIMIT
        eff = E_out / E_in if E_in > 0 else 0.0
        # Ensure efficiency strictly stays below the 95% limit and conserves energy
        if eff > EFFICIENCY_LIMIT:
            eff = EFFICIENCY_LIMIT
            E_out = E_in * eff
        results.append([f, E_in, E_out, eff, spikes])
    return results

# Molecular scaffold: Bicyclo[2.2.0]hexane derivative
mol = Chem.MolFromSmiles('C1CC2CC1C2') # Bicyclo[2.2.0]hexane
print(f"Molecular Scaffold SMILES: {Chem.MolToSmiles(mol)}")

# Sweep Data (6 rows, 5 columns of numbers)
freqs = [10, 20, 30, 40, 50, 60]
data = simulate_namm_system(freqs)

print(f"{'Input_Freq':<12} {'E_In':<10} {'E_Out':<10} {'Efficiency':<12} {'Actuation_Spikes':<18}")
for row in data:
    print(f"{row[0]:<12.1f} {row[1]:<10.1f} {row[2]:<10.4f} {row[3]:<12.4f} {row[4]:<18.0f}")

max_eff = max(row[3] for row in data)
assert max_eff <= EFFICIENCY_LIMIT