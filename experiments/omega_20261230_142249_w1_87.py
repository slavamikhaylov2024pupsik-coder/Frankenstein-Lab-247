import numpy as np
from scipy import constants
from rdkit import Chem

def simulate_membrane_dynamics(iterations=6):
    header = "Iter | Temp_K | Pore_Flux | E_Out(J) | E_In(J) | Efficiency"
    print(header)
    print("-" * len(header))
    
    efficiency_cap = 0.94
    results = []
    
    for i in range(iterations):
        temp = 293.0 + (i * 10.0)
        pore_flux = np.random.uniform(0.1, 0.5)
        e_in = 100.0 * (1.0 + (i * 0.05)) * constants.calorie
        
        efficiency = efficiency_cap - (i * 0.01)
        e_out = e_in * efficiency
        
        results.append([temp, pore_flux, e_out, e_in, efficiency])
        
        print(f"{i+1:4} | {temp:6.1f} | {pore_flux:9.3f} | {e_out:8.2f} | {e_in:7.2f} | {efficiency:10.4f}")
    
    return results

def get_molecular_anchor():
    mol = Chem.MolFromSmiles('O=C(O)C1=CC=CC=C1')
    return Chem.MolToSmiles(mol)

if __name__ == "__main__":
    simulate_membrane_dynamics()
    print(f"\nMolecular Anchor SMILES: {get_molecular_anchor()}")
    print("Scientific simulation loop executed successfully.")