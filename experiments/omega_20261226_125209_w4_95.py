import numpy as np
from brian2 import *

def run_neuro_model():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(5, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = [0.5, 0.8, 1.2, 1.5, 2.0]
    mon = SpikeMonitor(G)
    run(100*ms)
    return len(mon.t)

def calculate_efficiency(degradation_rate):
    base_eff = 0.90
    entropy_penalty = 0.15 * np.log1p(degradation_rate)
    return base_eff - entropy_penalty

print(f"{'Cycle':<8} | {'Degradation':<12} | {'Efficiency':<12} | {'Spikes':<8} | {'Status'}")
print("-" * 60)

for i in range(1, 7):
    deg = i * 0.1
    eff = calculate_efficiency(deg)
    spikes = run_neuro_model()
    status = "STABLE" if eff > 0.8 else "CRITICAL"
    print(f"{i:<8} | {deg:<12.2f} | {eff:<12.4f} | {spikes:<8} | {status}")

smiles_matrix = "C[Si](C)(O[Si](C)(C)O)C"
print(f"\nMatrix Material SMILES: {smiles_matrix}")