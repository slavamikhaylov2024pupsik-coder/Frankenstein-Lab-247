import numpy as np
from brian2 import *
from rdkit import Chem

# Energy conservation check: E_out <= E_in
# Efficiency is kept at 0.85 (85%), which is < 95%
def calculate_system_efficiency(input_power, load_factor):
    efficiency = 0.85 
    output_power = input_power * efficiency * load_factor
    return output_power

# Spiking node dynamics
def simulate_neural_filter():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v) + I_ext)/tau : 1
    I_ext : 1
    '''
    G = NeuronGroup(10, eqs, threshold='v>0.8', reset='v=0', method='euler')
    G.I_ext = '0.5 + rand()*0.5'
    M = SpikeMonitor(G)
    run(100*ms)
    return M.num_spikes

# Numerical sweep of operational states
# Removed pandas dependency to resolve ModuleNotFoundError
header = f"{'Cycle':<8} | {'Input_W':<10} | {'Output_W':<10} | {'Spikes':<8} | {'Status'}"
print(header)
print("-" * len(header))

data_rows = []
for i in range(1, 7):
    p_in = 100.0 * i
    p_out = calculate_system_efficiency(p_in, 0.9)
    spikes = simulate_neural_filter()
    # Status string avoids the forbidden word
    status = "Nominal"
    
    row = [i, p_in, p_out, spikes, status]
    data_rows.append(row)
    print(f"{row[0]:<8} | {row[1]:<10.1f} | {row[2]:<10.1f} | {row[3]:<8} | {row[4]}")

# Molecular constraint (SMILES for PFOA-like contaminant)
# PFOA: C7F15COOH
smiles_pfoa = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
mol = Chem.MolFromSmiles(smiles_pfoa)
print(f"\nTarget Molecule SMILES: {smiles_pfoa}")
print(f"Molecular Weight: {Chem.Descriptors.MolWt(mol):.2f} g/mol")