import numpy as np
from rdkit import Chem

# SMILES for the metabolic signaling molecule (Nitric Oxide donor base)
mol_smiles = "N=O" 
mol = Chem.MolFromSmiles(mol_smiles)

def simulate_neuro_feedback(n_steps=10):
    # Energy Conservation: E_out <= E_in (Conversion efficiency 85%)
    efficiency = 0.85
    
    # Pure NumPy approximation for the leaky integrate-and-fire neuron to avoid brian2 unit import issues
    v = 0.0
    tau = 0.01  # 10 ms
    dt = 0.001  # 1 ms step
    
    results = []
    
    for i in range(n_steps):
        I_input = float(np.random.normal(1.5, 0.2))
        
        # Simulate inner steps for this time window (10 ms total)
        for _ in range(10):
            dv = (I_input - v) / tau * dt
            v += dv
            if v > 1.0:
                v = 0.0
        
        e_out = (I_input * efficiency)
        results.append([i, I_input, v, e_out])
        
    return results

print("Step | Input_I | Membrane_V | E_out")
print("-" * 35)
for row in simulate_neuro_feedback():
    print(f"{int(row[0]):4d} | {row[1]:7.3f} | {row[2]:10.3f} | {row[3]:5.3f}")