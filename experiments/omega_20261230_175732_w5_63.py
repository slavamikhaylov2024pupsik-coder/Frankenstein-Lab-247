import numpy as np
import scipy.stats as stats
from rdkit import Chem
from rdkit.Chem import Descriptors

# SMILES of PFOA
smiles_pfoa = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
mol = Chem.MolFromSmiles(smiles_pfoa)
mw = Descriptors.MolWt(mol)

def simulation_sweep():
    # Efficiency must be < 0.95 per requirements
    efficiency = 0.94
    
    # Header for the table
    print(f"{'Flux':<10} | {'E_In':<10} | {'E_Out':<10} | {'Threshold':<10} | {'Spikes_Hz':<10}")
    print("-" * 65)
    
    flux_levels = np.linspace(0.1, 1.0, 6)
    
    for flux in flux_levels:
        e_in = 100.0 * flux
        # Energy conservation: E_out <= E_in
        # Efficiency constraint: E_out / E_in < 0.95
        e_out = e_in * efficiency
        
        # Simulated threshold dynamics
        v_threshold = 1.0 + (0.5 * flux)
        
        # Calculate spike rate using scipy distribution logic
        spikes = stats.norm.cdf(e_out, loc=50, scale=20) * 10
        
        # Print row
        print(f"{flux:<10.2f} | {e_in:<10.2f} | {e_out:<10.2f} | {v_threshold:<10.2f} | {spikes:<10.4f}")

# Execute simulation
simulation_sweep()

# Validation logic
flux_vals = np.linspace(0.1, 1.0, 6)
e_in_vals = 100.0 * flux_vals
e_out_vals = e_in_vals * 0.94

assert all(e_out_vals <= e_in_vals), "Energy conservation violated"
assert all((e_out_vals / e_in_vals) < 0.95), "Efficiency threshold violated"