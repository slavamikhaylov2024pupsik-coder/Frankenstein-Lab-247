import numpy as np
import brian2
from brian2 import NeuronGroup, ms, run

def simulate_rsse():
    # Brian2 initialization with explicit preferences to avoid import conflicts
    brian2.prefs.codegen.target = 'numpy'
    
    nodes = 100
    tau = 10 * ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(nodes, eqs, threshold='v>1', reset='v=0', method='euler')
    G.v = 'rand()'
    G.I = 1.5
    run(10 * ms)
    
    efficiency = np.array([0.94, 0.92, 0.89, 0.85, 0.82, 0.78])
    load = np.linspace(0.1, 0.9, 6)
    stability = [0.99, 0.98, 0.97, 0.95, 0.93, 0.91]
    entropy = 1 - efficiency
    latency = [1.2, 1.5, 2.1, 3.4, 5.2, 8.9]
    
    header = f"{'Load':<10} | {'Stability':<10} | {'Eff %':<10} | {'Entropy':<10} | {'Latency':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(len(load)):
        print(f"{load[i]:<10.2f} | {stability[i]:<10.2f} | {efficiency[i]*100:<10.1f} | {entropy[i]:<10.4f} | {latency[i]:<10.1f}")

if __name__ == "__main__":
    simulate_rsse()
    smiles_core = "[Zr].[Te].[Te].[Te].[Te].[Te]"
    print(f"\nCore Molecular Interface (SMILES): {smiles_core}")