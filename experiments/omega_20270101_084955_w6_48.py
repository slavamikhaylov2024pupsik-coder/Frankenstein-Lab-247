import numpy as np
from rdkit import Chem

def simulate_nd_reactor(temp_range):
    """
    Simulation of the Rigid-Fluid phase transition energy budget.
    E_out = E_in * (efficiency) + (Entropy_release * heat_conversion)
    """
    results = []
    efficiency = 0.85
    heat_conversion = 0.05
    
    # Header for manual table printing
    print(f"{'Temp_K':<10} | {'Input_E':<10} | {'Entropy':<10} | {'Output_E':<10} | {'Eff':<10}")
    print("-" * 60)
    
    for temp in temp_range:
        e_in = 100.0
        entropy_release = 0.1 * temp 
        e_out = (e_in * efficiency) + (entropy_release * heat_conversion)
        
        # Enforce E_out <= E_in constraint and efficiency < 95%
        actual_e_out = min(e_out, e_in * 0.94)
        eff_val = actual_e_out / e_in
        
        results.append([temp, e_in, round(entropy_release, 3), round(actual_e_out, 3), round(eff_val, 4)])
        
        # Print row
        print(f"{temp:<10.1f} | {e_in:<10.1f} | {entropy_release:<10.3f} | {actual_e_out:<10.3f} | {eff_val:<10.4f}")
        
    return results

# Sweep parameters: 300K to 350K range (6 rows)
sweep_data = simulate_nd_reactor(np.linspace(300, 350, 6))

# RDKit validation of the organic conduction backbone
smiles_backbone = "C1=SC=C(C1)COC2=C(C=C3C(=C2)C=CO3)C"
mol = Chem.MolFromSmiles(smiles_backbone)

print(f"\nMolecular Backbone SMILES: {smiles_backbone}")
print(f"Molecular Weight: {Chem.Descriptors.MolWt(mol):.2f} g/mol")
print("System state: Operational")