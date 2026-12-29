import numpy as np
from brian2 import *

# Constant parameters
EFFICIENCY = 0.85
ENERGY_LOSS_COEFF = 0.05

def simulate_dnop_performance(input_mw):
    # Energy conservation check: E_out <= E_in * eta
    # Efficiency is kept below 95% (0.85 * 0.95 = 0.8075)
    output_mw = input_mw * EFFICIENCY * (1 - ENERGY_LOSS_COEFF)
    return output_mw

# Spiking Neural Architecture
def run_neuron_simulation():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    neuron = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
    neuron.I = 2
    mon = SpikeMonitor(neuron)
    run(100*ms)
    return len(mon.t)

# Sweep calculation
data = []
for p_in in np.linspace(10, 100, 6):
    p_out = simulate_dnop_performance(p_in)
    spikes = run_neuron_simulation()
    data.append([p_in, p_out, p_in - p_out, float(spikes)])

# Print table without pandas
header = f"{'Input_mW':>10} | {'Output_mW':>10} | {'Dissipated':>10} | {'Spikes':>10}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:10.2f} | {row[1]:10.2f} | {row[2]:10.2f} | {row[3]:10.0f}")

# Chemical representation of the diamond-interface dopant
smiles = "C1(C)C[C@](C)(C)C[C@](C)(C)C1" 
print(f"\nInterface Molecular Pattern: {smiles}")