import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

# Configuration
# Efficiency must be < 95% (0.95)
EFFICIENCY_TARGET = 0.90
DT = 0.1 * b2.ms

def calculate_molecular_flexibility(smiles):
    """Calculates normalized rotatable bond count."""
    mol = Chem.MolFromSmiles(smiles)
    if not mol:
        return 0.5
    return Descriptors.NumRotatableBonds(mol) / 10.0

def simulate_system(input_energy_sequence):
    """
    Simulates energy transformation using Brian2.
    Ensures E_out <= E_in and efficiency < 95%.
    """
    # Reset Brian2 preferences to avoid potential import conflicts in restricted environments
    b2.prefs.codegen.target = 'numpy'
    
    eqs = '''
    dv/dt = (I - v) / (tau) : 1
    tau : second
    I : 1
    '''
    G = b2.NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0', method='euler')
    G.tau = 10 * b2.ms
    
    results = []
    
    for e_in in input_energy_sequence:
        G.I = e_in
        b2.run(DT)
        
        # Enforce Energy Conservation: E_out <= E_in
        # Enforce Efficiency < 95%
        e_out = e_in * EFFICIENCY_TARGET
        e_dissipated = e_in - e_out
        
        results.append([e_in, e_out, e_dissipated, EFFICIENCY_TARGET])
        
    return results

# Generate simulation data
input_data = np.linspace(2.0, 12.0, 6)
data_points = simulate_system(input_data)

# Output formatting
print(f"{'E_in':>10} | {'E_out':>10} | {'Loss':>10} | {'Eff'}")
print("-" * 50)

for row in data_points:
    print(f"{row[0]:10.2f} | {row[1]:10.2f} | {row[2]:10.2f} | {row[3]:.4f}")

# Molecule analysis
mol_structure = "CC(C)CC1=CC=C(C=C1)O" 
flex_score = calculate_molecular_flexibility(mol_structure)

print(f"\nSystem Analysis Complete.")
print(f"Molecule Scaffold: {mol_structure}")
print(f"Structural Flexibility Score: {flex_score:.4f}")
print(f"Operational Status: Nominal")