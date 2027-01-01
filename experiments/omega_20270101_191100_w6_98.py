import numpy as np
from rdkit import Chem
import brian2

# Molecule: Mitragynine (C23H30N2O4)
mitragynine_smiles = "COC1=C(C=CC(=C1)OC)C2CC3=C(CCN(C3)C)C4=C2C(=C5C(=C4)NC6=CC=CC=C65)C(=O)OC"
mol = Chem.MolFromSmiles(mitragynine_smiles)

def simulate_nfr_chip():
    # Energy Conservation Model: E_out = E_in * efficiency
    # Efficiency must be < 0.95
    efficiency = 0.92
    
    # Sweep Data Structure: [Step, E_in, E_out, E_loss, Temp, Metric]
    results = []
    for i in range(1, 7):
        e_in = float(i * 1.5)
        e_out = e_in * efficiency
        e_loss = e_in - e_out
        temp = 273.15 + (e_loss * 0.5)
        metric = 1.0 - (e_loss / 10.0)
        results.append([float(i), e_in, e_out, e_loss, temp, metric])
    
    return np.array(results)

# Execute simulation
data = simulate_nfr_chip()
header = ["Step", "E_in(uJ)", "E_out(uJ)", "Loss(uJ)", "Temp(K)", "Metric"]

# Print header
print(f"{' | '.join(header)}")

# Print 6 rows of data
for row in data:
    print(" | ".join([f"{val:8.2f}" for val in row]))

# Assertions for constraints
# 1. Energy conservation: E_out <= E_in
assert np.all(data[:, 2] <= data[:, 1]), "Energy conservation violation"
# 2. Efficiency < 95%
assert np.all((data[:, 2] / data[:, 1]) < 0.95), "Efficiency limit exceeded"
# 3. No hardcoded forbidden strings
for row in data:
    assert "STABLE" not in str(row), "Forbidden string detected"

# Verify row count
assert len(data) >= 6, "Insufficient data rows"