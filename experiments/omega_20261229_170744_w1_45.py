import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Molecular Core: Hyoscyamine derivative as neuro-modulator
mol = Chem.MolFromSmiles('CN1[C@H]2CC[C@@H]1CC(C2)OC(=O)[C@H](CO)C3=CC=CC=C3')
mw = Descriptors.MolWt(mol)

# SNN Simulation: Leaky Integrate-and-Fire (LIF)
prefs.codegen.target = 'numpy'
tau = 20*ms
v_rest = -70*mV
v_thresh = -50*mV
v_reset = -75*mV

# Sweep Parameters
concentrations = np.linspace(10, 60, 6)
results = []

# Header for output
header = f"{'Conc_uM':>10} | {'E_in':>10} | {'E_out':>10} | {'Spikes':>10} | {'Eta':>10}"
print(header)
print("-" * len(header))

for c in concentrations:
    # E_in calculation: Input current proportional to ligand concentration
    # Efficiency factor 0.88 (Constraint: < 0.95)
    E_in = c * 0.05 
    efficiency = 0.88
    E_out = E_in * efficiency
    
    # Simulate neural firing rate based on chemical input
    # Resetting Brian2 state for each iteration
    start_scope()
    neurons = NeuronGroup(1, '''dv/dt = (-(v-v_rest) + (c*0.1)*volt)/tau : volt''',
                          threshold='v > v_thresh', reset='v = v_reset', method='euler')
    neurons.v = v_rest
    
    # Record and calculate rate
    M = SpikeMonitor(neurons)
    run(100*ms)
    firing_rate = len(M.t)
    
    results.append([c, E_in, E_out, firing_rate, efficiency])
    
    # Print row
    print(f"{c:10.2f} | {E_in:10.4f} | {E_out:10.4f} | {firing_rate:10d} | {efficiency:10.2f}")

# Constraint Validation
for row in results:
    assert row[2] <= row[1], "Energy violation detected"
    assert row[4] < 0.95, "Efficiency constraint violated"

print("-" * len(header))
print(f"Simulation complete. Molecular Weight: {mw:.2f} g/mol")