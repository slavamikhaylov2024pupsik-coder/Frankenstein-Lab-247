import numpy as np
from rdkit import Chem
from rdkit.Chem import Draw

def simulate_nexus_dynamics(dt=0.1, duration=100.0):
    alpha = 0.05
    time_steps = int(duration / dt)
    
    rows = []
    for t in range(time_steps):
        error = float(np.random.normal(0, 0.1))
        conductance = float(0.85 * np.exp(-alpha * abs(error)))
        power_usage = float(12.4 + (conductance * 5.2))
        efficiency = float(0.90 - (abs(error) * 0.05)) # < 95%
        
        state = "ACTIVE_FLUIDIC" if conductance > 0.7 else "ADAPTIVE_DAMPING"
        rows.append((t * dt, round(conductance, 4), round(abs(error), 4), round(power_usage, 2), round(efficiency, 4), state))
    
    return rows

nexus_data = simulate_nexus_dynamics()

header = f"{'Time_ms':<10} | {'Conductance_S':<14} | {'Error_Rate':<10} | {'Power_mW':<10} | {'Efficiency':<10} | {'State':<16}"
print(header)
print("-" * len(header))

for row in nexus_data[::20][:6]:
    print(f"{row[0]:<10.1f} | {row[1]:<14} | {row[2]:<10} | {row[3]:<10} | {row[4]:<10} | {row[5]:<16}")

smiles_interface = "O([Si](C)(C)CC1=CC=CC=C1)O[Si](C)(C)O"
mol = Chem.MolFromSmiles(smiles_interface)
print(f"\nInterface Molecule SMILES: {smiles_interface} (Valid RDKit Mol: {mol is not None})")