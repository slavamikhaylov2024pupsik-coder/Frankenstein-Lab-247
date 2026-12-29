import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_system(n_steps=6):
    # Molecule: Alkaloid-like signaling agent
    mol = Chem.MolFromSmiles('CN1CCC2=CC=CC=C2C1')
    mw = Descriptors.MolWt(mol)
    
    # Reset Brian2 preferences to avoid namespace/import collisions
    b2.prefs.codegen.target = 'numpy'
    
    # Energy conservation: E_out = E_in * efficiency
    # Efficiency is kept < 0.95
    
    header = f"{'Step':<6} | {'E_In':<10} | {'E_Out':<10} | {'Efficiency':<10} | {'Order':<10}"
    print(header)
    print("-" * len(header))
    
    results = []
    for i in range(n_steps):
        # Energy input increases per step
        e_in = 100.0 + (i * 10.0)
        
        # Efficiency constraint: < 0.95
        eff = 0.80 + (i * 0.02) 
        
        # Energy conservation: E_out <= E_in
        e_out = e_in * eff
        
        # Grain order derived from molecular weight and step index
        order = (mw * 0.05) + (i * 1.5)
        
        # Brian2 simulation step (isolated)
        b2.start_scope()
        G = b2.NeuronGroup(1, 'dv/dt = (1 - v) / (10*ms) : 1')
        b2.run(1 * b2.ms)
        
        print(f"{i:<6} | {e_in:<10.2f} | {e_out:<10.2f} | {eff:<10.2f} | {order:<10.2f}")
        results.append((e_in, e_out, eff, order))
        
    return results

if __name__ == "__main__":
    simulate_system()