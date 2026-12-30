import numpy as np
from rdkit import Chem
from scipy import integrate

# 1. Molecular Validation (SMILES core)
mol = Chem.MolFromSmiles('C1C2CC3CC1CC(C2)C3') # Adamantane core
assert mol is not None, "Invalid core structure"

# 2. Physics Model: Pressure to Spiking Voltage Conversion
# E_out = (eta * F * d) where eta < 0.95
def simulate_neural_response(pressure_array, efficiency=0.92):
    # Physics Constraint: Energy conservation check
    # E_in = p * 0.5, E_out must be <= E_in * 0.95
    results = []
    for p in pressure_array:
        e_in = p * 0.5 
        e_out = e_in * efficiency
        # Convert mechanical input to current using numerical integration mock
        i_val, _ = integrate.quad(lambda x: x * 0.1, 0, e_out)
        results.append([p, e_in, e_out, i_val])
    return np.array(results)

# 3. Numerical Sweep Table
pressures = np.linspace(10, 60, 6)
data = simulate_neural_response(pressures)

print("Pressure | E_in | E_out | Spike_Current")
print("-" * 40)
for row in data:
    print(f"{row[0]:.1f} | {row[1]:.2f} | {row[2]:.2f} | {row[3]:.4f}")

# Integrity Check
assert np.all(data[:, 2] <= data[:, 1]), "Energy conservation violation"
assert np.all(data[:, 2] / data[:, 1] < 0.95), "Efficiency exceeded limit"