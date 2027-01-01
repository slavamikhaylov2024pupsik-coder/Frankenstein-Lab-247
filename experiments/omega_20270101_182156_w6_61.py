import numpy as np
import pandas as pd

def simulate_entropic_engine(steps=10):
    # Physics constants
    eta = 0.85  # Energy efficiency < 0.95
    v_in = 1.0  # Initial chemical potential
    
    results = []
    current_e = v_in
    
    for i in range(steps):
        # Entropy-driven degradation model: E_next = E_curr - loss + gain_from_decay
        # Degradation releases energy, but efficiency constraints apply
        decay_gain = 0.12 * np.exp(-0.05 * i)
        loss = current_e * (1 - eta)
        
        # Energy conservation constraint: E_out <= E_in
        output_energy = (current_e * eta) + (decay_gain * 0.5)
        
        results.append({
            "Step": i,
            "Input_Potential": round(current_e, 4),
            "Decay_Gain": round(decay_gain, 4),
            "Loss": round(loss, 4),
            "Output_Energy": round(output_energy, 4),
            "Efficiency": round(output_energy / (current_e + decay_gain), 4)
        })
        
        # Update potential for next cycle
        current_e = output_energy
        
    return pd.DataFrame(results)

# Execution and Validation
df = simulate_entropic_engine(steps=6)
print(df.to_string(index=False))

# SMILES validation for heterocyclic core
from rdkit import Chem
mol = Chem.MolFromSmiles('c1ncccc1') # Pyridine derivative core
if mol:
    print(f"\nMolecular core validity: {mol.GetNumAtoms()} atoms detected.")
else:
    print("Invalid core.")