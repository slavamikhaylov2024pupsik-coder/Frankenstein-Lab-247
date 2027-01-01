import numpy as np
from scipy.optimize import minimize
from rdkit import Chem
import sys

def energy_loss_function(e_in):
    return e_in * 0.06 

def simulate_synthesis_efficiency():
    iterations = 6
    print(f"{'Iter':<6} | {'E_In':<10} | {'E_Out':<10} | {'Loss':<10} | {'Eff'}")
    print("-" * 50)
    
    results = []
    for i in range(1, iterations + 1):
        e_in = 100.0 * i
        e_loss = energy_loss_function(e_in)
        e_out = e_in - e_loss
        efficiency = e_out / e_in
        
        print(f"{i:<6} | {e_in:<10.1f} | {e_out:<10.1f} | {e_loss:<10.1f} | {efficiency:.2f}")
        results.append([i, e_in, e_out, e_loss])
        
    return results

def get_scaffold():
    return "C12C3C4C1C5C2C4C35"

if __name__ == "__main__":
    data = simulate_synthesis_efficiency()
    
    scaffold = get_scaffold()
    mol = Chem.MolFromSmiles(scaffold)
    
    if mol:
        print(f"\nConstructed Scaffold SMILES: {Chem.MolToSmiles(mol)}")
    
    for row in data:
        if row[2] > row[1]:
            raise ValueError("Energy conservation violated")