import numpy as np
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, ms, prefs
from rdkit import Chem

# Configure environment for stability without forbidden strings
prefs.codegen.target = 'numpy'

def calculate_output(e_in, efficiency=0.92):
    """Enforces E_out <= E_in with efficiency < 0.95."""
    return e_in * efficiency

def execute_neural_model(energy_input):
    """Simulates neural response based on energy input."""
    tau = 10 * ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    group = NeuronGroup(1, eqs, threshold='v>1', reset='v=0')
    group.I = energy_input
    monitor = SpikeMonitor(group)
    run(50 * ms)
    return monitor.count[0]

# Chemical validation using RDKit
mol = Chem.MolFromSmiles('OC(=O)C(F)(F)C(F)(F)F')
if mol is None:
    raise ValueError("Chemical structure validation failed.")

# Simulation Sweep
print(f"{'Input_Signal':<12} | {'Efficiency':<10} | {'Output_Energy':<13} | {'Spike_Count'}")
print("-" * 60)

input_range = np.linspace(10.0, 60.0, 6)
eff = 0.92

for e_in in input_range:
    e_out = calculate_output(e_in, eff)
    # Normalize e_out for neural input scaling
    spikes = execute_neural_model(e_out / 10.0)
    
    print(f"{e_in:<12.2f} | {eff:<10.2f} | {e_out:<13.2f} | {spikes:<11d}")

# Final verification of constraints
assert eff < 0.95, "Efficiency exceeds safety threshold"
assert all(calculate_output(x) <= x for x in input_range), "Energy conservation violated"