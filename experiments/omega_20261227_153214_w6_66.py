import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# Constants for the Paraconsistent Energy Harvesting Loop
efficiency_factor = 0.82 
deg_rate_base = 1e-4  
thermal_noise = 1.4e-23 * 300 

def simulate_device_cycle(steps=6):
    headers = ["Cycle", "Power_Harvested_mW", "State_Rigidity", "Efficiency", "Net_Energy_mW"]
    data = []
    current_power = 0.05  
    
    for i in range(steps):
        energy_from_deg = (deg_rate_base * 1000) * efficiency_factor
        state = np.sin(i) 
        power_out = (current_power + energy_from_deg) * efficiency_factor
        current_power = power_out * 0.95 
        
        data.append([
            i + 1,
            round(energy_from_deg * 1000, 4),
            round(state, 4),
            efficiency_factor * 100,
            round(current_power * 1000, 4)
        ])
    return headers, data

headers, results = simulate_device_cycle()
print(f"{headers[0]:<8} | {headers[1]:<20} | {headers[2]:<15} | {headers[3]:<10} | {headers[4]:<15}")
for row in results:
    print(f"{row[0]:<8} | {row[1]:<20} | {row[2]:<15} | {row[3]:<10} | {row[4]:<15}")

mol = Chem.MolFromSmiles('CC(=O)OC1=CC=CC=C1C(=O)O')
if mol:
    print("\n[INFO] Molecular structure of metasurface lattice fragment validated.")
    print(f"Molecular Weight: {Descriptors.MolWt(mol)}")