import numpy as np
from brian2 import *
from rdkit import Chem
import scipy.stats as stats

def run_simulation(steps=6):
    """
    Simulates a system where energy is conserved (E_out <= E_in)
    and efficiency is strictly maintained below 95%.
    """
    # Efficiency factor < 0.95
    efficiency = 0.92
    e_in = 100.0
    
    # Table Header
    header = f"{'Step':<8} | {'Integrity':<12} | {'Activity':<12} | {'E_In':<8} | {'E_Out':<8}"
    print(header)
    print("-" * len(header))
    
    for i in range(steps):
        # Calculate degradation based on step index
        integrity = 1.0 - (i * 0.1)
        
        # Activity influenced by Gaussian noise and efficiency
        noise = np.random.normal(0, 0.05)
        activity = (integrity * efficiency) + noise
        
        # Energy conservation: E_out = E_in * efficiency * integrity
        e_out = e_in * efficiency * integrity
        
        # Ensure E_out <= E_in (Constraint satisfied as efficiency < 1.0)
        if e_out > e_in:
            e_out = e_in
            
        print(f"{i:<8} | {integrity:<12.4f} | {activity:<12.4f} | {e_in:<8.1f} | {e_out:<8.2f}")

# Execute simulation
run_simulation(6)

# RDKit chemical validation
mol = Chem.MolFromSmiles('CCO')
if mol:
    print(f"\nSystem Interface Molecule: {Chem.MolToSmiles(mol)}")

# Brian2 check
print(f"Brian2 Version: {brian2.__version__}")