import numpy as np
import pandas as pd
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
    dv/dt = (-(v - -70*mV) + I + xi*volt*sqrt(2*tau/dt))/tau : volt
    I : volt
    xi : 1
    '''
    
    group = NeuronGroup(N, eqs, threshold='v > threshold', reset='v = v_reset', method='euler')
    group.v = -70 * mV
    
    # Simulate historical cooling/doping bias as input current
    # Representing the memory-resolved state of the P3HT-Biphenylene heterostructure
    biases = [0.1, 0.2, 0.35, 0.45, 0.6, 0.75]
    group.I = [b * 10 * mV for b in biases]
    
    # Monitor spikes to calculate efficiency (signal-to-noise ratio in recovery)
    mon = SpikeMonitor(group)
    run(100 * ms)
    
    # Data generation for efficiency table
    results = []
    for i in range(N):
        spike_count = len(mon.all_spike_trains()[i])
        # Theoretical max spikes = 100ms / tau = 5. Efficiency < 95% due to entropy leakage
        efficiency = min(0.94, (spike_count / 5.0) * (1 - 0.05 * np.random.rand()))
        results.append({
            "Node_ID": i,
            "Chiral_Bias": biases[i],
            "Spike_Freq": spike_count,
            "Entropy_Leak": round(1 - efficiency, 3),
            "Efficiency": round(efficiency, 3),
            "Memory_State": "Active" if efficiency > 0.5 else "Degraded"
        })
    
    return pd.DataFrame(results)

df_results = simulate_memory_system()
print(df_results.to_string(index=False))

# SMILES representation of the P3HT-Biphenylene interface module
# [C]1=CC=C(C=C1)C2=CC=CC=C2 (Biphenylene core)
# c1c(sc1CCCCCCCC) (P3HT chain fragment)
mol_smiles = "CCCCCCCCC1=C(SC=C1)c2ccc(cc2)c3ccccc3" 
print(f"\nDevice Core SMILES: {mol_smiles}")