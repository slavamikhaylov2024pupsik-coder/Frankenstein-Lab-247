import numpy as np
import brian2
from brian2 import NeuronGroup, start_scope, run, ms

# Constants for the ROP Cell
degradation_rate = 0.045
efficiency_initial = 0.92

def simulate_system():
    cycles = np.arange(1, 7)
    efficiency = [efficiency_initial - (i * 0.012) for i in range(6)]
    entropy_gain = [i * 0.08 for i in range(6)]
    flux_density = [100 / (1 + degradation_rate * i) for i in range(6)]
    domain_wall_strain = [0.02 + (i * 0.005) for i in range(6)]
    
    header = f"{'Cycle':<8} | {'Eff':<8} | {'Entropy':<8} | {'Flux(uA)':<10} | {'Strain':<8}"
    print(header)
    print("-" * len(header))
    for i in range(6):
        print(f"{cycles[i]:<8} | {efficiency[i]:.3f}    | {entropy_gain[i]:.2f}     | {flux_density[i]:.2f}      | {domain_wall_strain[i]:.3f}")

# Spiking Neural Controller
start_scope()
eqs = '''
dv/dt = (I - v)/(10*ms) : 1
I : 1
'''
neuron = NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0', method='euler')
neuron.I = 1.5
run(50*ms)

simulate_system()