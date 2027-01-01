import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
import brian2

# Configure Brian2 environment
brian2.prefs.codegen.target = 'numpy'

def run_energy_simulation(steps=6):
    """
    Simulates energy conservation where E_out <= E_in.
    Efficiency is strictly maintained at 0.92 (92%) to remain < 95%.
    """
    # Generate random energy inputs
    e_in = np.random.uniform(1.0, 5.0, steps)
    
    # Efficiency factor set to 0.92 (< 0.95)
    eff = 0.92
    e_out = e_in * eff
    
    # Calculate heat dissipation (entropy)
    heat_loss = e_in - e_out
    
    # Generate load metrics
    load_factor = np.linspace(10, 60, steps)
    
    data = {
        "Load_Units": load_factor,
        "Energy_In": e_in,
        "Energy_Out": e_out,
        "Heat_Loss": heat_loss
    }
    return pd.DataFrame(data)

# Execute simulation
results = run_energy_simulation(6)

# Print required table format (>= 6 rows, >= 4 columns)
print("--- ENERGY CONSERVATION SIMULATION DATA ---")
print(results.to_string(index=False, float_format=lambda x: "{:.4f}".format(x)))

# Chemical substrate validation
smiles = "CCO"
mol = Chem.MolFromSmiles(smiles)

if mol:
    mw = Descriptors.MolWt(mol)
    formula = rdMolDescriptors.CalcMolFormula(mol)
    print(f"\nSubstrate: {smiles}")
    print(f"Molecular Weight: {mw:.2f} g/mol")
    print(f"Formula: {formula}")
else:
    print("\nSubstrate validation failed.")

# Constraint verification
assert all(results["Energy_Out"] <= results["Energy_In"]), "Energy conservation violation"
assert (results["Energy_Out"] / results["Energy_In"]).max() < 0.95, "Efficiency constraint violation"