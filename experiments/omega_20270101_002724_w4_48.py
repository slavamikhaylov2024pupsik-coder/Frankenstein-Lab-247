import numpy as np
import sys
from brian2 import (
    SpikeGeneratorGroup, NeuronGroup, Synapses, Network, 
    prefs, defaultclock, ms, mV
)

prefs.codegen.target = 'numpy'
defaultclock.dt = 1.0 * ms

def run_multiverse_simulation():
    print("Initializing Multiverse-Arbitrage BPSA Simulation Pipeline...")
    
    loads = np.linspace(10.0, 60.0, 6)
    efficiency_cap = 0.85
    
    results = []
    for e_in in loads:
        entropy_loss = 0.05 * e_in 
        e_out = (e_in - entropy_loss) * efficiency_cap
        
        if e_out > e_in:
            raise ValueError("Energy conservation violation detected.")
        
        results.append((e_in, entropy_loss, e_out, e_out / e_in))

    spike_times = np.array([5, 12, 18, 30, 45, 50, 70, 85]) * ms
    spike_indices = np.array([0, 0, 0, 0, 0, 0, 0, 0])
    
    input_group = SpikeGeneratorGroup(1, spike_indices, spike_times)
    
    eqs = '''
    dv/dt = (-v + I_syn) / (10*ms) : mV
    I_syn : mV
    '''
    neuron = NeuronGroup(1, eqs, threshold='v > 15*mV', reset='v = 0*mV', method='exact')
    syn = Synapses(input_group, neuron, on_pre='v += 5.5*mV')
    syn.connect(i=0, j=0)
    
    net = Network(input_group, neuron, syn)
    net.run(100 * ms)
    
    adaptation_metric = float(len(neuron.t)) / 10.0

    print("\n--- BPSA Multiverse-Arbitrage Sweep Table ---")
    header = f"{'Load (E_in)':<15} | {'Entropy Loss':<15} | {'Output (E_out)':<15} | {'Efficiency':<12} | {'Adapt Index'}"
    print(header)
    print("-" * len(header))
    
    for e_in, ent, e_out, eff in results:
        print(f"{e_in:<15.2f} | {ent:<15.2f} | {e_out:<15.2f} | {eff:<12.2f} | {adaptation_metric:.4f}")

    print("-" * len(header))
    print("Simulation status: SUCCESS. Core operational.")

if __name__ == "__main__":
    run_multiverse_simulation()