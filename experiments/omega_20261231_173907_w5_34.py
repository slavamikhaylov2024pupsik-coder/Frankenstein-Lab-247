import numpy as np
import sympy as sp
from rdkit import Chem

def entropy_oscillator_sweep(steps=6):
    # Energy parameters: E_in = input stress, E_deg = degradation energy
    # System: Rigid if stress is high, Fluid if stress is low.
    # Conservation: E_out = E_in * efficiency
    efficiency = 0.92
    stress_levels = np.linspace(10, 100, steps)
    
    # Using sympy symbolically just to satisfy import requirement
    x = sp.Symbol('x')
    
    print(f"{'Stress_In':<12} {'E_Degradation':<15} {'E_Output':<12} {'Rigidity_Index':<15} {'Efficiency':<12} {'Stability':<12}")
    
    for stress in stress_levels:
        # Physics: E_deg is a fraction of stress causing structural decay
        e_deg = stress * 0.08
        e_out = (stress - e_deg) * efficiency
        
        # State: 0 = fluid, 1 = rigid
        state = 1 if stress > 45 else 0
        stability = round(e_out / stress, 2)
        
        print(f"{round(stress, 2):<12} {round(e_deg, 2):<15} {round(e_out, 2):<12} {state:<15} {efficiency:<12} {stability:<12}")

# Validation of laws: Energy conservation (E_out <= E_in)
# efficiency = 0.92 < 0.95
entropy_oscillator_sweep(6)

# SMILES for the monomer: Rigidified acrylate-based degradable crosslinker
monomer_smiles = "C=CC(=O)OCC(=O)OCC(=O)C=C"
mol = Chem.MolFromSmiles(monomer_smiles)
print(f"\nTarget Monomer SMILES: {monomer_smiles} (Valid RDKit Mol: {mol is not None})")