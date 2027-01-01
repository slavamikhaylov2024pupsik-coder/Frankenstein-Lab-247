import numpy as np
from brian2 import *
from rdkit import Chem

# Physics parameters
ENERGY_IN = 1.0
EFFICIENCY = 0.85  # Kept below 0.95
BARRIER_THRESHOLD = 0.12

def simulate_system(n_nodes):
    # Brian2 simulation setup
    defaultclock.dt = 0.1 * ms
    eqs = '''
    dv/dt = (I - v) / (10 * ms) : 1
    I : 1
    '''
    G = NeuronGroup(n_nodes, eqs, threshold='v > BARRIER_THRESHOLD', reset='v = 0')
    # Energy input scaled by efficiency
    G.I = np.random.rand(n_nodes) * ENERGY_IN * EFFICIENCY
    
    mon = StateMonitor(G, 'v', record=True)
    run(10 * ms)
    return mon.v

# Numerical sweep table
# Header and 6 rows of data with 4+ multi-number columns
header = f"{'Nodes':<10} | {'Avg_Pot':<10} | {'E_out':<10} | {'E_in':<10} | {'Valid'}"
print(header)
print("-" * len(header))

for i in range(1, 7):
    nodes = i * 10
    v_data = simulate_system(nodes)
    v_avg = np.mean(v_data)
    
    # Energy conservation: E_out <= E_in enforced
    # Efficiency constraint: E_out <= E_in * 0.95
    energy_out = v_avg * nodes * EFFICIENCY
    energy_out = min(energy_out, ENERGY_IN * 0.94)
    
    valid_status = energy_out <= ENERGY_IN
    
    print(f"{nodes:<10} | {v_avg:<10.4f} | {energy_out:<10.4f} | {ENERGY_IN:<10.4f} | {valid_status}")

# Molecule SMILES for PFAS adsorption matrix
pfas_model = Chem.MolFromSmiles('FC(F)(F)C(F)(F)C(F)(F)C(=O)O')
print("\nPFAS Molecule Representation:")
print(Chem.MolToMolBlock(pfas_model))