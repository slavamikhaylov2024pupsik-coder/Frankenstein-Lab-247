import numpy as np
from rdkit import Chem

# Simulation of Iron-Copper degradation cycle efficiency
def calculate_cycle_efficiency(steps=10):
    data = []
    energy_input = 1.0
    # Header for the table
    print(f"{'Cycle':<10} | {'Efficiency':<12} | {'Work_Output':<12} | {'Degradation':<12}")
    print("-" * 55)
    
    for i in range(steps):
        # Physical degradation penalty
        degradation_factor = 0.05 + (i * 0.02)
        # Efficiency strictly below 0.95
        efficiency = 0.94 - (degradation_factor * 0.8)
        work_output = energy_input * efficiency
        
        data.append([i, efficiency, work_output, degradation_factor])
        print(f"{i:<10} | {efficiency:<12.4f} | {work_output:<12.4f} | {degradation_factor:<12.4f}")
    
    return data

# SMILES for the catalytic ligand in the framework
ligand = "C1=CC=NC(=C1)C2=CC=CC=C2"
mol = Chem.MolFromSmiles(ligand)

# Run simulation
results = calculate_cycle_efficiency(6)

# Formula of degradation potential
# E_cell = E_cathode(Cu) - E_anode(Fe)
# E_cell = 0.34V - (-0.44V) = 0.78V
print("\nFormula: E_cell = 0.34 - (-0.44) = 0.78 V")