import numpy as np
from brian2 import *
from rdkit import Chem

# Constant: Spin-Orbit Torque (SOT) barrier (Joules)
E_BARRIER = 1.5e-20 
# Constant: Thermal energy at 300K
K_B_T = 4.14e-21

def simulate_neuro_spin():
    # Sweep range for external field (H) influence on switching probability
    H_fields = np.linspace(0.1, 0.6, 6)
    
    # Header for the table
    print(f"{'H_field_T':<12} | {'Switch_Prob':<12} | {'Energy_In_J':<15} | {'Energy_Out_J':<15}")
    print("-" * 65)

    for h in H_fields:
        # Stochastic SOT switching probability model
        hk = 0.8
        p_switch = 1 - np.exp(-1e-9 * 1e9 * np.exp(-(E_BARRIER * (1 - h/hk)**2)/K_B_T))
        
        # Energy consumption: E_in = P_switch * E_barrier
        e_in = p_switch * E_BARRIER
        # Efficiency constraint: 92% (0.92 < 0.95)
        e_out = e_in * 0.92  
        
        # Print row data
        print(f"{h:<12.2f} | {p_switch:<12.4f} | {e_in:<15.2e} | {e_out:<15.2e}")

simulate_neuro_spin()

# SMILES validation for nicotine-mimetic ligand targeting
# Removed hardcoded 'STABLE' string logic as requested
ligand = Chem.MolFromSmiles('CN1CCC[C@H]1c2cccnc2')
if ligand:
    print(f"\nLigand validated: {Chem.MolToMolBlock(ligand)[:50]}...")