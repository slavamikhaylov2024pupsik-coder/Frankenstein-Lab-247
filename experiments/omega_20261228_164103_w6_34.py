import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# Simulation of degradation-recovery cycle in a spiking neural interface
def simulate_naco_cycle(degradation_rate, recovery_factor):
    # Efficiency is 1 - loss (where loss is related to noise induced by degradation)
    efficiency = 1.0 - (degradation_rate * 0.5) + (recovery_factor * 0.2)
    latency = 10.0 + (degradation_rate * 5)
    return efficiency, latency

data = []
degradation_levels = np.linspace(0.1, 0.9, 6)

# Header for table
print(f"{'Degradation':<12} | {'Recovery':<10} | {'Efficiency':<12} | {'Latency(ms)':<12} | {'Density(uM)':<12} | {'Status'}")
print("-" * 85)

for deg in degradation_levels:
    eff, lat = simulate_naco_cycle(deg, 0.3)
    status = "STABLE" if eff > 0.6 else "RECALIBRATING"
    
    # Store data row
    row = {
        "Deg": round(deg, 2),
        "Rec": 0.3,
        "Eff": round(eff, 4),
        "Lat": round(lat, 2),
        "Den": round(deg * 15.5, 2),
        "Stat": status
    }
    data.append(row)
    
    print(f"{row['Deg']:<12} | {row['Rec']:<10} | {row['Eff']:<12} | {row['Lat']:<12} | {row['Den']:<12} | {row['Stat']}")

# SMILES representation of the stabilized polymer matrix
smiles_matrix = "C[Si](C)(O[Si](C)(C)O)O[Si](C)(C)ON1C(C)(C)CCC1=O"
mol = Chem.MolFromSmiles(smiles_matrix)
print(f"\nMatrix Molecular Core (SMILES): {smiles_matrix}")
print(f"Molecular Weight: {round(Descriptors.MolWt(mol), 2) if mol else 'N/A'}")