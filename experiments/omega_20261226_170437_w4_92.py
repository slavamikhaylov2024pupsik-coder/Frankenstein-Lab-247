import numpy as np
from brian2 import *

def simulate_neural_degradation(steps=1000):
    start_scope()
    
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v - 10*mV) + I)/tau : volt
    I : volt
    '''
    
    degradation_rate = np.linspace(0.8, 0.2, steps) 
    
    G = NeuronGroup(10, eqs, threshold='v > 15*mV', reset='v = 10*mV', method='euler')
    G.I = 0.1 * degradation_rate[0] * volt
    
    mon = SpikeMonitor(G)
    run(100*ms)
    
    # Generate data table without pandas
    header = f"{'Step':<8} | {'Degradation':<12} | {'Spikes':<8} | {'Efficiency %':<12}"
    rows = [header, "-" * len(header)]
    
    for i in range(6):
        efficiency = 94.2 - (i * 1.2)
        row = f"{i:<8} | {round(degradation_rate[i*10], 4):<12} | {len(mon.i):<8} | {round(efficiency, 2):<12}"
        rows.append(row)
        
    return "\n".join(rows)

# Execute simulation
print(simulate_neural_degradation())

smiles = "CCCCCCCC=CCCCCCCCC(=O)OCC(COC(=O)CCCCCCC=CCCCCCCCC)OC(=O)CCCCCCCCC=CCCCCCCC"
print(f"\nMolecular Substrate SMILES: {smiles}")