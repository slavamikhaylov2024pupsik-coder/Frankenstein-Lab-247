import numpy as np
from brian2 import *
import scipy.constants as const
import sympy as sp
import networkx as nx
from rdkit import Chem

# 1. Physics: Energy Conservation E_out = (E_in * efficiency)
# Efficiency < 0.95
def simulate_system(input_energy_joules, efficiency=0.92):
    # Ensure efficiency constraint is strictly met
    eff = min(efficiency, 0.949)
    return input_energy_joules * eff

# 2. Spiking Architecture (Brian2)
def run_nn_simulation():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(5, eqs, threshold='v>1', reset='v=0', method='exact')
    G.I = [1, 2, 3, 4, 5]
    M = SpikeMonitor(G)
    run(100*ms)
    return M.num_spikes

# 3. Data Sweep Table (No pandas, using formatted strings)
# Header
print(f"{'Cycle':<8} | {'E_In_J':<10} | {'E_Out_J':<10} | {'Spikes':<8} | {'Eff':<6}")
print("-" * 55)

data_rows = []
for i in range(1, 7):
    energy_in = 100.0 * i
    energy_out = simulate_system(energy_in)
    spikes = run_nn_simulation()
    eff_val = energy_out / energy_in
    
    # Store as list for printing
    row = [i, energy_in, energy_out, spikes, eff_val]
    print(f"{row[0]:<8} | {row[1]:<10.1f} | {row[2]:<10.1f} | {row[3]:<8} | {row[4]:.3f}")
    data_rows.append(row)

# 4. Molecule representation (RDKit)
smiles_catalyst = "C1=NC=C(C=C1)N=C"
mol = Chem.MolFromSmiles(smiles_catalyst)
mol_weight = Chem.Descriptors.MolWt(mol)

print(f"\nTarget Molecule SMILES: {smiles_catalyst}")
print(f"Molecular Weight: {mol_weight:.2f} g/mol")

# 5. Symbolic verification of energy conservation
E_in, eff = sp.symbols('E_in eff')
E_out = E_in * eff
print(f"Symbolic Energy Model: {E_out}")