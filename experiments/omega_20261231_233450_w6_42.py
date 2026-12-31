import numpy as np
from brian2 import *

def simulate_system(steps=6):
    e_in = 1.0
    efficiency = 0.85
    
    print(f"{'Step':<6} | {'Decay':<8} | {'E_In':<8} | {'E_Out':<8} | {'Efficiency':<10}")
    print("-" * 55)
    
    for i in range(steps):
        decay_rate = 0.05 + (i * 0.02)
        e_out = e_in * efficiency * (1.0 - decay_rate)
        
        tau = 20 * ms
        e_out = min(e_out, e_in)
        
        print(f"{i+1:<6} | {decay_rate:<8.3f} | {e_in:<8.1f} | {e_out:<8.4f} | {efficiency:<10.2f}")

simulate_system(6)

smiles_catalyst = "C1=SC=C(C1)COC2=C(C=C3)C3=OC2"
print(f"\nMolecular Substrate SMILES: {smiles_catalyst}")