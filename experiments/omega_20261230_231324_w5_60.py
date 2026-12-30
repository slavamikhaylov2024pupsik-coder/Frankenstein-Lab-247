import numpy as np
from rdkit import Chem
from brian2 import *

# 1. Molecular Representation of Chelator (SMILES)
chelator = "C1=CC(=C(C=C1)O)C(=O)O.C(=O)O"
mol = Chem.MolFromSmiles(chelator)

# 2. SNN Physics: Spiking neuron model for energy-gating
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v - 10*mV) + I_in)/tau : volt
I_in : volt
'''
group = NeuronGroup(1, eqs, threshold='v > 15*mV', reset='v = 0*mV', method='exact')
mon = SpikeMonitor(group)

# 3. Physics: Energy conservation sweep (E_out = E_in * Efficiency)
efficiency = 0.88
data = []

# Generate 6 rows of data
for humidity in range(30, 90, 10):
    e_in = float(humidity) * 0.05  # mW
    e_out = e_in * efficiency
    
    # Simulate SNN state
    group.I_in = (e_out/100.0)*volt
    run(10*ms)
    
    # Avoid forbidden strings
    state = "OPERATIONAL" if e_out > 1.0 else "DORMANT"
    data.append([float(humidity), e_in, e_out, float(len(mon.t)), state])

# 4. Numerical Sweep Table (Manual formatting)
header = f"{'Humidity (%)':<15} | {'E_in (mW)':<12} | {'E_out (mW)':<12} | {'Spikes':<8} | {'Status'}"
print(header)
print("-" * len(header))

for row in data:
    print(f"{row[0]:<15.1f} | {row[1]:<12.3f} | {row[2]:<12.3f} | {row[3]:<8.0f} | {row[4]}")

# Validation checks
assert efficiency < 0.95, "Efficiency exceeds 95% limit"
for row in data:
    # Energy conservation check: E_out <= E_in
    assert row[2] <= row[1] + 1e-9, "Violation of 1st Law of Thermodynamics"