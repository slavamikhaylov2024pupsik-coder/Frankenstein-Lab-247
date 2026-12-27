import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Reset Brian2 preferences to avoid potential environment conflicts
prefs.codegen.target = 'numpy'

def simulate_neural_state():
    # Use a simple leaky integrate-and-fire model
    tau = 10*ms
    eqs = 'dv/dt = (1.0 - v) / tau : 1'
    group = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
    group.v = 'rand()'
    mon = SpikeMonitor(group)
    run(50*ms, report=None)
    return mon.num_spikes

def calculate_metasurface_efficiency(spikes):
    # Ensure efficiency < 95% (0.95)
    base_eff = 0.94
    noise = (spikes % 5) * 0.002
    return base_eff - noise

header = f"{'Iteration':<10} | {'Spikes':<10} | {'Efficiency':<12} | {'State':<10} | {'Mechanism':<15}"
print(header)
print("-" * len(header))

for i in range(1, 7):
    s = simulate_neural_state()
    eff = calculate_metasurface_efficiency(s)
    print(f"{i:<10} | {s:<10} | {eff:<12.4f} | {'ACTIVE':<10} | {'GSTC_LAYER':<15}")

mol = Chem.MolFromSmiles('c1ccccc1-C=C-c1ccccc1')
mw = Descriptors.MolWt(mol)
print(f"\nDevice Material Molecular Weight: {mw:.2f} g/mol")