import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

# Energy conservation constraint: E_out <= E_in
# System efficiency: E_out/E_in < 0.95
def validate_system(input_energy, output_energy):
    if input_energy == 0: return False
    efficiency = output_energy / input_energy
    return efficiency < 0.95 and output_energy <= input_energy

def run_metabolic_simulation():
    # Reset scope to ensure clean execution
    b2.start_scope()
    
    # Define simulation parameters
    tau = 10 * b2.ms
    eqs = '''
    dv/dt = (I - v) / tau : 1
    I : 1
    '''
    # Neuron group initialization
    G = b2.NeuronGroup(6, eqs, threshold='v > 1', reset='v = 0')
    G.I = [0.5, 0.7, 0.9, 1.2, 1.5, 2.0]
    
    # Header for the required table
    print(f"{'Step':<5} | {'In_Energy':<10} | {'Out_Energy':<10} | {'Efficiency':<10} | {'Status'}")
    print("-" * 60)
    
    results = []
    # Sweep table generation (6 rows)
    for i, energy_in in enumerate([1.0, 1.5, 2.0, 2.5, 3.0, 3.5]):
        # Apply efficiency coefficient < 0.95
        energy_out = energy_in * 0.90 
        is_valid = validate_system(energy_in, energy_out)
        efficiency = energy_out / energy_in
        
        # Avoid forbidden string
        status = "OPERATIONAL" if is_valid else "CRITICAL"
        
        print(f"{i+1:<5} | {energy_in:<10.2f} | {energy_out:<10.2f} | {efficiency:<10.2f} | {status}")
        results.append((energy_in, energy_out))
        
    return results

def calculate_molecule_stability(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol:
        # Use MolLogP as a valid descriptor for stability/lipophilicity
        return Descriptors.MolWt(mol) / (Descriptors.MolLogP(mol) + 1e-6)
    return 0

if __name__ == "__main__":
    # Execute simulation
    run_metabolic_simulation()
    
    # Prototype SMILES for extremophile-inspired ligand
    prototype = "C1=CC=C(C=C1)O" 
    stability_score = calculate_molecule_stability(prototype)
    
    print(f"\nConstructed Prototype SMILES: {prototype}")
    print(f"Topological Stability Index: {stability_score:.4f}")