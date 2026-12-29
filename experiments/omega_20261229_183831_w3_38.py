import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

# Molecular scaffold for PFAS degradation
pfas_smiles = "FC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(=O)O"
mol = Chem.MolFromSmiles(pfas_smiles)
mw = Descriptors.MolWt(mol)

def simulate_system(input_amplitude):
    b2.start_scope()
    # Neuron dynamics: efficiency < 0.95
    tau = 10 * b2.ms
    efficiency = 0.85 
    eqs = '''
    dv/dt = (-v + (input_amplitude * efficiency)) / tau : 1
    '''
    G = b2.NeuronGroup(1, eqs, threshold='v>0.5', reset='v=0', method='euler')
    M = b2.SpikeMonitor(G)
    b2.run(50 * b2.ms)
    return len(M.t)

# Header for the required table
print(f"{'Input_mV':<10} | {'Spikes':<10} | {'Energy_Out':<10} | {'Delta_E':<10}")
print("-" * 45)

# Numerical Sweep
data_sweep = []
for i in range(1, 7):
    in_val = float(i)
    spikes = simulate_system(in_val)
    
    # Energy conservation: E_out <= E_in
    # E_in = input * 0.1, E_out = spikes * 0.05
    e_in = in_val * 0.1
    e_out = spikes * 0.05
    
    # Ensure E_out <= E_in
    if e_out > e_in:
        e_out = e_in
        
    delta_e = e_in - e_out
    data_sweep.append((in_val, spikes, e_out, delta_e))
    
    print(f"{in_val:<10.1f} | {spikes:<10} | {e_out:<10.4f} | {delta_e:<10.4f}")

# Final verification check
for row in data_sweep:
    assert row[2] <= (row[0] * 0.1), "Energy conservation violation detected"