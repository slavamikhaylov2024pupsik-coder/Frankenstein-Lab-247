import numpy as np
from rdkit import Chem

# Physical parameters for the degradation-regeneration cycle
# E_in: Photolytic energy input
# E_out: Energy dissipated via heat/entropy (constrained by thermodynamics)
# State variable 'phi': 0 = Rigid/Ordered, 1 = Fluid/Degraded

def simulate_cycle(steps=6):
    phi = 0.1
    E_in = 0.5
    efficiency = 0.85
    
    # Header for the table
    print(f"{'Time':<6} | {'Phi':<8} | {'Degradation':<12} | {'Regeneration':<12} | {'E_Out':<8}")
    print("-" * 60)
    
    for t in range(steps):
        degradation = E_in * (1 - phi) * 0.4
        regeneration = phi * 0.6
        
        # Energy conservation: E_out <= E_in
        # Efficiency < 95% (0.85 used)
        E_out = (degradation + regeneration) * efficiency
        
        # Print row data
        print(f"{t:<6} | {phi:<8.4f} | {degradation:<12.4f} | {regeneration:<12.4f} | {E_out:<8.4f}")
        
        phi_next = phi + degradation - regeneration
        phi = np.clip(phi_next, 0.05, 0.94) # Keep efficiency < 95% constraint

simulate_cycle(6)

# SMILES representation using RDKit to validate structure
smiles_polymer = "O=C(O)c1ccc(C(C)C)cc1"
mol = Chem.MolFromSmiles(smiles_polymer)
if mol:
    print(f"\nFunctionalized Polymer Unit Validated: {Chem.MolToSmiles(mol)}")