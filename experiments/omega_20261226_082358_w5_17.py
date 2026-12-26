import numpy as np
import brian2
from brian2 import NeuronGroup, start_scope, run, ms

def simulate_synaptic_response():
    toxin_levels = np.linspace(0.1, 0.9, 6)
    
    # Efficiency calculation: eta < 0.95
    eta = 0.94 * (1 - np.exp(-toxin_levels * 0.5))
    memory_factor = 1.0 - (0.02 * toxin_levels)
    spiking_rate = eta * memory_factor * 100
    entropy = np.log(1 + toxin_levels)
    
    header = f"{'Toxin':<10} | {'Eff':<10} | {'Mem':<10} | {'Hz':<10} | {'Ent':<10}"
    print(header)
    print("-" * len(header))
    for i in range(len(toxin_levels)):
        print(f"{toxin_levels[i]:<10.2f} | {eta[i]:<10.4f} | {memory_factor[i]:<10.4f} | {spiking_rate[i]:<10.2f} | {entropy[i]:<10.4f}")

def validate_spiking_network():
    start_scope()
    tau = 10 * ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(6, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2]
    run(100 * ms)

if __name__ == "__main__":
    simulate_synaptic_response()
    validate_spiking_network()