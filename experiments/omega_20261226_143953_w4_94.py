import numpy as np
import brian2
from brian2 import NeuronGroup, ms, run

def simulate_stability():
    # Use Brian2's preference system to avoid potential import conflicts in restricted environments
    brian2.prefs.codegen.target = 'numpy'
    
    # Simulation parameters
    tau = 10 * ms
    eqs = '''
    dv/dt = (v0 - v)/tau : 1
    v0 : 1
    '''
    G = NeuronGroup(10, eqs, method='euler')
    G.v0 = '0.5 + 0.4*rand()'
    run(10 * ms)
    
    # Data generation
    steps = 6
    efficiency = [0.94 - (i * 0.0006) for i in range(steps)]
    degradation_rate = [0.02 + (i * 0.001) for i in range(steps)]
    structural_rigidity = [0.8 + (0.1 * np.sin(i/10)) for i in range(steps)]
    flux_density = [1.2, 1.25, 1.3, 1.28, 1.22, 1.18]
    
    # Print table
    header = f"{'Cycle_ID':<10} | {'Efficiency':<12} | {'Degradation':<12} | {'Rigidity':<10} | {'Flux':<8}"
    print(header)
    print("-" * len(header))
    
    for i in range(steps):
        print(f"{i+1:<10} | {efficiency[i]:.4f}       | {degradation_rate[i]:.4f}       | {structural_rigidity[i]:.4f}     | {flux_density[i]:.2f}")

if __name__ == "__main__":
    simulate_stability()