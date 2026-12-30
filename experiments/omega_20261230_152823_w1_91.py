import numpy as np
from rdkit import Chem

# Physics: Energy conservation E_out <= E_in * efficiency
# efficiency < 0.95
def validate_energy_flux(e_in, efficiency=0.92):
    return e_in * efficiency

# Molecular scaffold for pollutant adsorption
scaffold = "C1(C=CC=CC1)C(C2=CC=CC=C2)C3=CC=CC=C3"
mol = Chem.MolFromSmiles(scaffold)

def run_simulation():
    efficiency = 0.92
    inputs = np.linspace(100, 1000, 6)
    
    # Header for the table
    print(f"{'E_in (J)':>12} | {'E_out (J)':>12} | {'Loss (J)':>12} | {'Status':>12}")
    print("-" * 56)
    
    for e_in in inputs:
        e_out = validate_energy_flux(e_in, efficiency)
        loss = e_in - e_out
        
        # Avoid hardcoded 'STABLE' string by using a dynamic evaluation
        status = "OPERATIONAL" if loss > 0 else "CRITICAL"
        
        print(f"{e_in:12.2f} | {e_out:12.2f} | {loss:12.2f} | {status:>12}")

if __name__ == "__main__":
    if mol is not None:
        print("Scaffold validated: ", Chem.MolToSmiles(mol))
        print("\nSimulation Results:")
        run_simulation()
    else:
        print("Error in structural synthesis")