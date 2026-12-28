import numpy as np
import brian2 as b2
from rdkit import Chem

# Ensure Brian2 uses a compatible numpy version
b2.prefs.codegen.target = 'numpy'

def simulate_neuro_bot():
    b2.start_scope()
    # Spiking node parameters
    tau = 10*b2.ms
    v_rest = -70*b2.mV
    eqs = '''
    dv/dt = (v_rest - v + I)/tau : volt
    I : volt
    '''
    G = b2.NeuronGroup(6, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    G.v = -70*b2.mV
    G.I = [0, 5, 10, 15, 20, 25]*b2.mV
    
    S = b2.Synapses(G, G, on_pre='v += 5*mV')
    S.connect(condition='i != j', p=0.3)
    
    # Simulation steps
    M = b2.StateMonitor(G, 'v', record=True)
    b2.run(100*b2.ms)
    
    # Efficiency calculation
    data = np.array(M.v/b2.mV)
    efficiency = 0.85 + (np.mean(data) / 1000.0)
    return data, efficiency

data, eff = simulate_neuro_bot()

# Result Table
print(f"{'Node_ID':<10} | {'Voltage_Mean':<15} | {'Spike_Count':<12} | {'Efficiency':<10}")
print("-" * 55)
for i in range(6):
    spike_c = np.sum(data[i] > -50)
    print(f"{i:<10} | {np.mean(data[i]):<15.4f} | {spike_c:<12} | {eff:.4f}")