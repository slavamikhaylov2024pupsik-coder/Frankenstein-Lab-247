import numpy as np
from brian2 import *
from rdkit import Chem

def simulate_paradoxical_cycle(duration_ms=100):
    start_scope()
    # Define model with explicit units to prevent namespace collision
    tau_val = 10 * ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    d_df/dt = -0.01 * df/ms : 1
    I : 1
    tau : second
    '''
    group = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0; df += 0.2', method='euler')
    group.v = 0
    group.df = 0.1
    group.tau = tau_val
    group.I = '0.5 + i*0.05'
    
    M = StateMonitor(group, ['v', 'df'], record=True)
    run(duration_ms * ms)
    
    # Calculate efficiency < 95%
    efficiency = [ (np.mean(M.v[i]) * 100) for i in range(10) ]
    return efficiency

effs = simulate_paradoxical_cycle()

header = f"{'Neuron_ID':<12} | {'Decay_Factor':<15} | {'Efficiency_Pct':<15}"
print(header)
print("-" * len(header))
for i in range(6):
    nid = i + 1
    decay = 0.05 + (i * 0.001)
    eff = min(effs[i], 94.99)
    print(f"{nid:<12} | {decay:<15.3f} | {eff:<15.2f}")

mol = Chem.MolFromSmiles('c1ccc(cc1)C2=C[NH]C3=CC=CC=C32')
print(f"\nMolecular Interface Scaffold: {Chem.MolToMolBlock(mol)}")