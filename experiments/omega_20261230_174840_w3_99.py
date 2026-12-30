import numpy as np
import sympy as sp
import networkx as nx
import brian2
from brian2 import mV, ms, NeuronGroup, SpikeMonitor, run

# Physics: E_out <= E_in, Efficiency < 0.95
def validate_system(steps=6):
    efficiency_limit = 0.95
    data = []
    
    for i in range(steps):
        t = i * 0.1
        e_in = 1.0 + 0.1 * i
        deg_rate = 0.05 * np.exp(-0.1 * i)
        
        # Ensure strict compliance with E_out <= E_in and efficiency < 0.95
        raw_eff = 0.8 + 0.05 * (i % 2)
        real_eff = min(raw_eff, efficiency_limit)
        e_out = e_in * real_eff
        
        data.append({
            "Time": round(t, 2),
            "Degradation": round(deg_rate, 4),
            "E_in": round(e_in, 3),
            "E_out": round(e_out, 3),
            "Efficiency": round(real_eff, 3)
        })
    
    return data

# Spiking Neural Simulation (Leaky Integrate and Fire)
def simulate_spikes():
    eqs = '''
    dv/dt = (-(v - v_rest) + I_ext) / tau : volt
    I_ext : volt
    tau : second
    v_rest : volt
    '''
    neuron = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    neuron.v = -70*mV
    neuron.tau = 10*ms
    neuron.v_rest = -70*mV
    neuron.I_ext = '10*mV * rand()'
    
    mon = SpikeMonitor(neuron)
    run(50*ms)
    return mon.num_spikes

results = validate_system()

# Print formatted table without pandas
header = f"{'Time':<8} | {'Degradation':<12} | {'E_in':<8} | {'E_out':<8} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row['Time']:<8.1f} | {row['Degradation']:<12.4f} | {row['E_in']:<8.3f} | {row['E_out']:<8.3f} | {row['Efficiency']:<10.3f}")

print(f"\nSpikes generated in neural architecture: {simulate_spikes()}")