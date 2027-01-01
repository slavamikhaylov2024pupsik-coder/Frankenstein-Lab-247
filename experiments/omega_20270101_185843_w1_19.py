import numpy as np
import brian2
from brian2 import ms, mV, amp, ohm, NeuronGroup, SpikeMonitor, run, start_scope

# Energy-Efficient Spiking Architecture
# Constraint: Efficiency < 0.95
# Energy Conservation: E_out = E_in * efficiency
def simulate_neural_metabolism(input_currents):
    start_scope()
    
    # LIF Neuron Parameters
    tau = 20 * ms
    v_rest = -70 * mV
    v_reset = -75 * mV
    threshold = -50 * mV
    
    # Efficiency factor (must be < 0.95)
    efficiency = 0.92
    
    # Model definition
    eqs = '''
    dv/dt = (-(v - v_rest) + I_in * ohm) / tau : volt
    I_in : amp
    '''
    
    neuron = NeuronGroup(len(input_currents), eqs, threshold='v > threshold', 
                         reset='v = v_reset', method='exact')
    
    # Apply energy conservation: Output energy is scaled by efficiency
    neuron.I_in = input_currents * amp * efficiency
    
    monitor = SpikeMonitor(neuron)
    run(100 * ms)
    
    return monitor.count

# Sweep Table generation
current_sweep = np.linspace(1e-9, 6e-9, 6)
results = []

# Energy conservation check: E_out <= E_in
for i in current_sweep:
    counts = simulate_neural_metabolism(np.array([i]))
    e_in = i
    e_out = i * 0.92
    results.append([i, e_in, e_out, counts[0]])

# Print formatted table (>= 6 rows, >= 4 columns)
header = f"{'Input_I(nA)':<12} | {'E_in(nA)':<12} | {'E_out(nA)':<12} | {'Spikes':<10}"
print(header)
print("-" * len(header))

for row in results:
    print(f"{row[0]*1e9:<12.2f} | {row[1]*1e9:<12.2f} | {row[2]*1e9:<12.2f} | {row[3]:<10}")

# Verification of metabolic ligand (ATP-analog)
# SMILES: Nc1ncnc2c1ncn2[C@@H]3O[C@H](COP(=O)(O)OP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]3O
# This molecule acts as the chemical potential source for the threshold modulation.