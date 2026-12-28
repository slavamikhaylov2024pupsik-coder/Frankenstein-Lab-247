import numpy as np
from rdkit import Chem

def simulate_system():
    # Parameters
    time_steps = 100
    pfas_conc = np.linspace(0, 5.0, time_steps)
    # E(t) = E0 * exp(-k * C_pfas)
    E_modulus = 1.0 * np.exp(-0.2 * pfas_conc)
    
    # Efficiency < 95% (Baseline 85%)
    control_signal = 0.85 * E_modulus
    
    # Header
    print(f"{'Time_Step':<12} | {'PFAS_Conc':<10} | {'E_Modulus':<10} | {'Efficiency':<10} | {'State'}")
    print("-" * 65)
    
    # Print >= 5 rows
    for i in range(0, 100, 20):
        conc = round(pfas_conc[i], 2)
        mod = round(E_modulus[i], 3)
        eff = round(control_signal[i] * 100, 2)
        state = "Active" if E_modulus[i] > 0.5 else "Degraded"
        print(f"{i:<12} | {conc:<10} | {mod:<10} | {eff:<10} | {state}")

simulate_system()

# Chemical structure validation
mol1 = Chem.MolFromSmiles('C=CC1=CC=CC=C1')
mol2 = Chem.MolFromSmiles('C=CC(C)C(=O)O')
print(f"\nSMILES Validation: {Chem.MolToMolBlock(mol1).splitlines()[0]}")