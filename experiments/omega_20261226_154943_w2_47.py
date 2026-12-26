import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# Molecular structure: Degradable backbone snippet (Polyethylene terephthalate chain)
smiles = "C(=O)c1ccc(cc1)C(=O)OCC"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# Simulating degradation-to-energy cycle
steps = 6
headers = ["Cycle_ID", "Efficiency", "Power_mW", "Rigidity_Index", "Degradation_State"]
data = []

for i in range(1, steps + 1):
    # Degradation efficiency drops as structural rigidity increases
    efficiency = 0.94 - (i * 0.015)
    # Power generation based on degradation rate
    power_mw = (mw * 0.12) / i
    # Structural state: 0 = Fluid, 1 = Rigid
    rigidity = 0.4 + (i * 0.1)
    
    state = "Active" if i < 4 else "Stabilized"
    data.append([i, round(efficiency, 3), round(power_mw, 2), round(rigidity, 2), state])

# Print table using string formatting
print(f"{headers[0]:<10} {headers[1]:<12} {headers[2]:<12} {headers[3]:<16} {headers[4]:<12}")
print("-" * 70)
for row in data:
    print(f"{row[0]:<10} {row[1]:<12} {row[2]:<12} {row[3]:<16} {row[4]:<12}")

# Formula for the energy balance:
# E_total = Sum(dE/dt * dt) where dE/dt ~ Rate of polymer aging
# E_stabilization = k * (V_applied^2)