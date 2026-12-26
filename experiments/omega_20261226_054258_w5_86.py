import numpy as np
import brian2
from brian2 import NeuronGroup, ms, mV, run

def simulate_neural_interface(n_neurons=100):
    # Brian2 simulation setup
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + 60*mV))/tau : volt
    '''
    group = NeuronGroup(n_neurons, eqs, threshold='v > -50*mV', reset='v = -70*mV')
    run(10*ms)
    
    # Efficiency calculation: Efficiency < 95%
    t = np.linspace(0, 100, 6)
    deg = 1 - np.exp(-0.02 * t)
    eff = 0.94 * (1 - (0.05 * deg))
    res = 0.85 * (1 - deg)
    sync = 0.92 * (1 - 0.01 * deg)
    status = ["Stable" if e > 0.9 else "Calibrating" for e in eff]
    
    # Print table manually
    header = f"{'Time':<10} | {'Degradation':<12} | {'Resonance':<10} | {'Sync':<8} | {'Efficiency':<10} | {'Status'}"
    print(header)
    print("-" * len(header))
    for i in range(len(t)):
        print(f"{t[i]:<10.1f} | {deg[i]:<12.4f} | {res[i]:<10.4f} | {sync[i]:<8.4f} | {eff[i]:<10.4f} | {status[i]}")

if __name__ == "__main__":
    simulate_neural_interface()
    smiles_interface = "C(C)CC(C)CC(C)C"
    print(f"\nInterface Molecule Base SMILES: {smiles_interface}")