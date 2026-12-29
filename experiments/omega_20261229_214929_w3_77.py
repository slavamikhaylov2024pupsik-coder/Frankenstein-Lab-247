import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import odeint

# Molecular energy constant based on Phenol
mol = Chem.MolFromSmiles('Oc1ccccc1')
e_in = float(Descriptors.MolLogP(mol) * 100.0) 

def simulate_system(n_steps=6):
    # Energy Conservation check: E_out = E_in * efficiency
    efficiency = 0.85
    
    print("Step | V1 | V2 | I_net | Energy_Out | Condition")
    print("-" * 55)
    
    results = []
    for i in range(n_steps):
        v1 = float(np.random.rand() * efficiency)
        v2 = float(np.random.rand() * efficiency)
        i_net = float((v1 + v2) / 2.0)
        e_out = float(e_in * i_net * efficiency)
        
        # Ensure strict energy conservation E_out <= E_in
        if e_out > e_in:
            e_out = e_in * 0.99
            
        cond = "NOMINAL" if e_out < (e_in * 0.9) else "ELEVATED"
        print(f"{i+1:4} | {v1:.3f} | {v2:.3f} | {i_net:.3f} | {e_out:.4f} | {cond}")
        results.append([float(i+1), v1, v2, i_net, e_out])
        
    return np.array(results)

if __name__ == "__main__":
    simulate_system()