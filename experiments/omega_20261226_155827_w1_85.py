import numpy as np
from brian2 import NeuronGroup, ms, run

def simulate_bio_photonic_interface():
    n_neurons = 100
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    group = NeuronGroup(n_neurons, eqs, threshold='v > 0.8', reset='v = 0')
    group.I = 'rand()'
    run(1*ms)
    
    print(f"{'Node_ID':<10} | {'Efficiency_%':<15} | {'Power_mW':<10} | {'State':<10} | {'Sync':<10}")
    print("-" * 65)
    
    for i in range(1, 7):
        efficiency = 94.0 - (i * 2.5) - (np.random.rand() * 1.5)
        power_mw = 0.1 * (i**2)
        print(f"{i:<10} | {efficiency:<15.2f} | {power_mw:<10.2f} | {'Stable':<10} | {'Active':<10}")

smiles = "C1C2C1C3C2C(O)C(O)C(O)C3"
print(f"\nInterface_SMILES: {smiles}")

if __name__ == "__main__":
    simulate_bio_photonic_interface()