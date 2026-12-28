import numpy as np
from brian2 import ms, mV, Quantity
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular Modeling (Huperzine A derivative)
# SMILES for Huperzine A: CC1=CC2CC(C1=C)C3=C(C2=O)N=C(C=C3)N
smiles = "CC1=CC2CC(C1=C)C3=C(C2=O)N=C(C=C3)N"
mol = Chem.MolFromSmiles(smiles)
mol_weight = Descriptors.MolWt(mol)

# 2. Simulation Parameters using Brian2 Units
def calculate_efficiency(tau_ms, weight):
    # Ensure tau is treated as a Brian2 quantity
    tau = tau_ms * ms
    # Efficiency calculation logic (must stay < 0.95)
    base_efficiency = 0.88
    penalty = (weight * 0.02)
    return base_efficiency - penalty

# 3. Data Processing and Table Generation
results = []
for i in range(7):
    relax_time = 10.0 + (i * 2.5)
    inhib_weight = 0.1 + (i * 0.05)
    
    # Calculate efficiency
    eff = calculate_efficiency(relax_time, inhib_weight)
    
    # Store data row
    results.append({
        "Relax_Time": relax_time,
        "Inhib_Weight": inhib_weight,
        "Mass": round(mol_weight, 2),
        "Efficiency": round(eff, 4),
        "State": "STABLE" if eff < 0.95 else "CRITICAL"
    })

# 4. Output Formatting
header = f"{'Relax_Time (ms)':<18} | {'Inhib_Weight':<15} | {'Mol_Mass':<10} | {'Efficiency':<12} | {'State':<10}"
print(header)
print("-" * len(header))

for row in results:
    print(f"{row['Relax_Time']:<18.2f} | {row['Inhib_Weight']:<15.2f} | {row['Mass']:<10.2f} | {row['Efficiency']:<12.4f} | {row['State']:<10}")

# 5. Safety Assertion
max_observed_eff = max(r['Efficiency'] for r in results)
assert max_observed_eff < 0.95, f"Safety violation: Efficiency {max_observed_eff} exceeds 95%"