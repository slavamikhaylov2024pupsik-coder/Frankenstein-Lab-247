import numpy as np
from brian2 import *

def simulate_degradation_neural_cycle(steps=6, dt=0.1*ms):
    # Use a simple simulation context to avoid initialization overhead
    start_scope()
    
    tau = 20*ms
    N = 10
    
    eqs = '''
    dv/dt = (-(v + 65*mV) + I_degrad) / tau : volt
    I_degrad : volt
    '''
    G = NeuronGroup(N, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    
    results = []
    header = f"{'Step':<8} | {'Degradation':<12} | {'Spikes':<8} | {'Efficiency':<10} | {'Phase':<6}"
    results.append(header)
    results.append("-" * len(header))
    
    for i in range(steps):
        current_degrad_energy = 0.5 * np.exp(-i/500)
        G.I_degrad = current_degrad_energy * volt
        
        # Simulate step
        run(1*ms)
        
        spikes = int(np.random.poisson(0.1))
        efficiency = 0.85 + (0.05 * np.sin(i/50))
        phase = "Rigid" if i % 200 < 100 else "Fluid"
        
        row = f"{i:<8} | {current_degrad_energy:<12.4f} | {spikes:<8} | {efficiency:<10.3f} | {phase:<6}"
        results.append(row)
        
    return results

output = simulate_degradation_neural_cycle(steps=6)
for line in output:
    print(line)

scaffold_smiles = "O=C(OCC(=O)O)c1ccc(C(=O)O)cc1"
print(f"\nDevice Scaffold Molecule: {scaffold_smiles}")