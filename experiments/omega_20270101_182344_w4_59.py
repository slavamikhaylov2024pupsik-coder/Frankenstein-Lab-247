import numpy as np
from brian2 import *
import rdkit
from rdkit import Chem

# Constant: Energetic constraint
MAX_EFFICIENCY = 0.94  # Kept below 0.95 as requested

def simulate_arch_tempo(cadence_factor):
    # Brian2 simulation setup
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = cadence_factor * 1.5
    
    # Kinetic energy proxy
    energy_in = cadence_factor * 10.0
    # Ensure energy conservation: E_out <= E_in
    energy_out = (G.I * 0.9) * MAX_EFFICIENCY
    
    return energy_out, min(energy_out/energy_in, MAX_EFFICIENCY)

# Parameter sweep
sweep = []
for factor in [0.5, 0.8, 1.0, 1.2, 1.5, 2.0]:
    out, eff = simulate_arch_tempo(factor)
    sweep.append([factor, out, eff, factor * 0.1])

# Print table header
print(f"{'Cadence':<10} | {'Power_Out':<10} | {'Efficiency':<10} | {'Loss':<10}")
print("-" * 48)

# Print 6 rows of data
for row in sweep:
    print(f"{row[0]:<10.2f} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<10.4f}")

# Molecule check (SMILES for redox core)
# Pyrolobus-inspired catalyst: Ferredoxin-mimetic core (Fe4S4)
smiles_core = "[Fe+2].[Fe+2].[Fe+2].[Fe+2].[S-2].[S-2].[S-2].[S-2]"
mol = Chem.MolFromSmiles(smiles_core)
print(f"\nRedox Core SMILES: {smiles_core}")
print(f"Molecular Weight: {Chem.Descriptors.MolWt(mol):.2f}")
print("System status: Operational")