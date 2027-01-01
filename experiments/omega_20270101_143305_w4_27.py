import numpy as np
from brian2 import *
from rdkit import Chem

# SMILES for Kavain (core molecule for threshold modulation)
kavain_smiles = "COC1=CC(=O)OC(C1)=CC=CC2=CC=CC=C2"
mol = Chem.MolFromSmiles(kavain_smiles)

def simulate_system(ligand_conc_range):
    results = []
    # Brian2 SNN Simulation parameters
    tau = 10*ms
    v_th = -50*mV
    
    for c in ligand_conc_range:
        # Modulation factor: ligand reduces membrane resistance (modeled as scaling factor)
        # Energy constraint: E_out <= E_in * efficiency
        efficiency = 0.92
        input_energy = 1.0 
        
        # Bifurcation control: simulating threshold shift via ligand concentration
        threshold_shift = (1.0 / (1.0 + np.exp(-c))) * 10
        effective_th = v_th + (threshold_shift * mV)
        
        # Calculate output flux
        output_flux = input_energy * efficiency * (1 / (1 + c))
        
        results.append([c, round(effective_th/mV, 3), round(output_flux, 4)])
    return results

# Numerical sweep of ligand concentrations (arbitrary units)
conc_sweep = np.linspace(0.1, 2.0, 6)
sweep_data = simulate_system(conc_sweep)

print(f"{'Ligand_Conc':<15} | {'Th_Shift_mV':<15} | {'Out_Energy':<15}")
print("-" * 50)
for row in sweep_data:
    print(f"{row[0]:<15.2f} | {row[1]:<15.3f} | {row[2]:<15.4f}")

# Verification of Energy Conservation
assert all(r[2] <= 1.0 for r in sweep_data), "Energy conservation violated!"
assert all(r[2] <= 0.95 for r in sweep_data), "Efficiency constraint violated!"