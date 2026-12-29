import numpy as np
from brian2 import *
from rdkit import Chem

def run_assd_simulation(steps=1000):
    input_energy = 1.0  
    efficiency = 0.85   
    
    results = []
    for noise_intensity in np.linspace(0.1, 0.6, 6):
        delta_w = np.random.normal(0, noise_intensity, steps)
        w_t = np.cumsum(delta_w * efficiency)
        
        avg_w = np.mean(w_t)
        energy_out = np.abs(avg_w) * 0.05
        
        valid_conservation = energy_out <= (input_energy * efficiency)
        
        results.append([
            round(float(noise_intensity), 2),
            round(float(avg_w), 4),
            round(float(energy_out), 4),
            int(valid_conservation)
        ])
    
    return results

data = run_assd_simulation()

print(f"{'Noise':<10} | {'Avg_W':<10} | {'E_Out':<10} | {'Valid'}")
print("-" * 45)

for row in data:
    print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<10} | {row[3]}")

mol = Chem.MolFromSmiles("O=Fe")
print(f"\nRDKit Molecule Atoms: {mol.GetNumAtoms()}")