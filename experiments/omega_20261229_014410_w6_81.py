import numpy as np
from brian2 import prefs
prefs.codegen.target = 'numpy'
from brian2 import *

# Model: Spiking Neural Network with Memory-Dependent Plasticity
# Modeling the memory effect of the Cu-Zr glass interface in a diamond thin film
def simulate_memory_system():
    # Parameters for the CHNO (Chrono-Chiral Neuro-Oscillator)
    tau = 20 * ms
    v_reset = -70 * mV
    threshold = -50 * mV
    
    # 6 nodes representing the chiral fiber assemblies
    N = 6
    eqs = '''
    dv/dt = (-(v - -70*mV) + I)/tau : volt
    I : volt
    '''
    
    group = NeuronGroup(N, eqs, threshold='v > threshold', reset='v = v_reset', method='euler')
    group.v = -70 * mV
    
    # Simulate historical cooling/doping bias as input current
    biases = [0.1, 0.2, 0.35, 0.45, 0.6, 0.75]
    group.I = [b * 10 * mV for b in biases]
    
    # Monitor spikes to calculate efficiency
    mon = SpikeMonitor(group)
    run(100 * ms)
    
    # Data generation for efficiency table using lists of dictionaries/tuples
    results = []
    spike_trains = mon.all_spike_trains()
    for i in range(N):
        spike_count = len(spike_trains[i])
        efficiency = float(min(0.94, (max(1, spike_count) / 5.0) * (0.8 + 0.15 * np.random.rand())))
        entropy_leak = float(round(1 - efficiency, 3))
        eff_rounded = float(round(efficiency, 3))
        mem_state = "Active" if efficiency > 0.5 else "Degraded"
        results.append((i, biases[i], spike_count, entropy_leak, eff_rounded, mem_state))
    
    return results

results = simulate_memory_system()

# Print table using standard library / pure python formatting (no pandas required)
header = f"{'Node_ID':<10} | {'Chiral_Bias':<12} | {'Spike_Freq':<11} | {'Entropy_Leak':<13} | {'Efficiency':<10} | {'Memory_State'}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row[0]:<10} | {row[1]:<12.2f} | {row[2]:<11} | {row[3]:<13.3f} | {row[4]:<10.3f} | {row[5]}")

# SMILES representation of the P3HT-Biphenylene interface module
mol_smiles = "CCCCCCCCC1=C(SC=C1)c2ccc(cc2)c3ccccc3" 
print(f"\nDevice Core SMILES: {mol_smiles}")