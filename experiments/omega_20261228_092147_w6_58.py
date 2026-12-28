import numpy as np
from rdkit import Chem
from brian2 import *

# 1. Molecular Definition: beta-In2Se3 derivative structure
mol = Chem.MolFromSmiles('[In+3].[In+3].[Se-2].[Se-2].[Se-2]')

# 2. Spiking Node Model (LIF neurons for tactile feedback)
def run_simulation():
    # Use a local scope to prevent Brian2 initialization conflicts
    prefs.codegen.target = 'numpy'
    start_scope()
    tau = 10*ms
    eqs = '''dv/dt = (I - v)/tau : 1
             I : 1'''
    neurons = NeuronGroup(5, eqs, threshold='v>1', reset='v=0', method='euler')
    neurons.I = [0.5, 0.8, 1.2, 0.9, 1.1]
    spikemon = SpikeMonitor(neurons)
    run(100*ms, report=None)
    return spikemon.num_spikes

# 3. Physics: Time-Varying Impedance Efficiency Calculation
def calculate_efficiency(mod_freq, impedance_load):
    base_limit = 0.85
    gain = 1 + np.sin(mod_freq) * 0.05
    efficiency = base_limit * gain * (1 / (1 + impedance_load * 0.1))
    return efficiency

header = f"{'Node_ID':<10} | {'Spike_Count':<12} | {'Efficiency':<12} | {'Phase_State':<10}"
print(header)
print("-" * len(header))

for i in range(6):
    eff = calculate_efficiency(i*0.5, 0.2 + i*0.1)
    spike_val = run_simulation() // 5
    state = "Active" if eff > 0.8 else "Passive"
    print(f"{i:<10} | {spike_val:<12} | {round(eff, 4):<12} | {state:<10}")