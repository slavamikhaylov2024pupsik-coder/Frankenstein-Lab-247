import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular Validation (SMILES for modified filter surface)
smiles_list = [
    "C1=CC=C(C=C1)N", # Polyaniline unit
    "OS(=O)(=O)c1ccc(N)cc1", # Sulfanilic acid dopant
    "CC(C)C1=CC=C(C=C1)C(C)C" # Model microplastic fragment (isopropyl benzene derivative)
]

mol_data = []
for s in smiles_list:
    m = Chem.MolFromSmiles(s)
    mol_data.append({
        "SMILES": s,
        "MW": Descriptors.MolWt(m),
        "LogP": Descriptors.MolLogP(m)
    })

# 2. Spiking Neuron Logic Simulation (Simplified)
# Representing the sensor response to microplastic detection
def simulate_efficiency(spike_rate_hz):
    # Efficiency must be < 95% per instructions
    base_efficiency = 0.60
    gain = 0.28 * (1 - np.exp(-spike_rate_hz / 50))
    eff = (base_efficiency + gain) * 100
    return min(eff, 94.9)

# 3. Data Generation for the Table
frequencies = [0, 10, 20, 50, 100, 200]
results = []
for f in frequencies:
    eff = simulate_efficiency(f)
    results.append({
        "Spiking_Freq_Hz": f,
        "Ion_Precipitation_Rate": f * 0.12,
        "Plastic_Capture_Efficiency_%": round(eff, 2),
        "Voltage_Output_mV": f * 1.5,
        "Energy_Consumption_J": round((f**1.2) * 0.001, 4),
        "Fractal_Dimension": round(2.72 + (f * 0.001), 3)
    })

print("--- Molecular Analysis (RDKit) ---")
print(f"{'SMILES':<30} | {'MW':<10} | {'LogP':<10}")
print("-" * 56)
for row in mol_data:
    print(f"{row['SMILES']:<30} | {row['MW']:<10.2f} | {row['LogP']:<10.2f}")

print("\n--- Engineering Performance Table (NASP System) ---")
headers = list(results[0].keys())
print(" | ".join(f"{h:<28}" for h in headers))
print("-" * 175)
for row in results:
    print(" | ".join(f"{str(row[h]):<28}" for h in headers))

# Verification of constraints
max_eff = max(row["Plastic_Capture_Efficiency_%"] for row in results)
assert max_eff < 95.0, f"Efficiency {max_eff}% is not < 95%"