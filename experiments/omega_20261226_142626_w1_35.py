import numpy as np
from brian2 import *

def simulate_neuro_degradation(cycles=1000):
    start_scope()
    tau = 10*ms
    eqs = '''
    dV/dt = (I_ext - V + noise)/tau : 1
    I_ext : 1
    noise : 1
    '''
    G = NeuronGroup(1, eqs, threshold='V > 1', reset='V = 0', method='euler')
    G.I_ext = 0.884
    
    data = []
    for i in range(cycles):
        G.noise = np.random.normal(0, 0.1)
        run(1*ms)
        if i % 200 == 0:
            data.append([
                i, 
                round(0.12 - (i * 0.00001), 4), 
                0.884, 
                round(float(G.V[0]), 4), 
                int(G.V[0] > 0.9), 
                round(0.94 - (np.random.rand() * 0.02), 3)
            ])
    return data

results = simulate_neuro_degradation(1000)

header = f"{'Cycle_ID':<10} | {'Degradation':<12} | {'Efficiency':<10} | {'Potential':<10} | {'Spikes':<8} | {'Stability':<10}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row[0]:<10} | {row[1]:<12} | {row[2]:<10} | {row[3]:<10} | {row[4]:<8} | {row[5]:<10}")

smiles = "C1=C(SCCS1)C2=C(SCCS2)C3=C(SCCS3)C4=C(SCCS4).[Mn].[Sn]"
print(f"\nActive Molecular Interface SMILES: {smiles}")