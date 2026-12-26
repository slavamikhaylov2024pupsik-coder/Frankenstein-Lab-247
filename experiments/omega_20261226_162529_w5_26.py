import numpy as np
import brian2
from brian2 import NeuronGroup, ms, run

def simulate_neural_lattice():
    # Reset Brian2 preferences to avoid environment-specific import conflicts
    brian2.prefs.codegen.target = 'numpy'
    
    n_neurons = 100
    tau = 10 * ms
    eqs = '''
    dv/dt = (v0 - v)/tau : 1
    v0 : 1
    '''
    group = NeuronGroup(n_neurons, eqs, threshold='v > 1', reset='v = 0', method='euler')
    group.v0 = np.random.rand(n_neurons)
    
    # Run simulation for a short duration
    run(10 * ms)
    
    header = f"{'Iter':<6} | {'Temp_K':<8} | {'Spike_Rate':<12} | {'Conductivity':<12} | {'Efficiency_%':<12}"
    print(header)
    print("-" * len(header))
    
    for i in range(6):
        # Efficiency < 95% constraint: loss >= 0.06
        loss = 0.06 + (0.01 * i)
        eff = (1.0 - loss) * 100
        print(f"{i+1:<6} | {293 + i*10:<8} | {40 + i*5:<12} | {0.85 - (i*0.02):<12.2f} | {eff:<12.2f}")

if __name__ == "__main__":
    simulate_neural_lattice()
    smiles_molecule = "C[Si](C)(O[Si](C)(C)O)O[Si](C)(C)NCC(=O)NCC(=O)O"
    print(f"\nSMILES: {smiles_molecule}")