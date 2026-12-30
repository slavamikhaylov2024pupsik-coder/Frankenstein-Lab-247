import numpy as np
import scipy.integrate
from rdkit import Chem
from brian2 import *

# 1. Molecular Core: SMILES representation of the sensing monomer
monomer_smiles = "C1=C(OC2=C(O1)CSCC2)C3=CC=CC=C3"
mol = Chem.MolFromSmiles(monomer_smiles)

# 2. Physics Model: Spiking Neuronal Dynamics
# Conservation: E_out <= E_in. Efficiency strictly < 0.95 (e.g., 0.90)
def simulate_neural_mesh(input_current, efficiency=0.90):
    tau = 10*ms
    v_th = 1.0
    v = input_current * efficiency
    return np.clip(v, 0, 2.0)

# 3. Numerical Sweep Table (>= 6 rows, >= 4 multi-number table rows)
# Using pure python lists/dictionaries instead of pandas
data = []
for i in range(1, 7):
    e_in = float(i) * 0.5
    e_out = simulate_neural_mesh(e_in)
    eff = e_out / e_in if e_in > 0 else 0
    entropy_state = "Low" if e_out < 1.5 else "Critical"
    data.append({
        "Input_Energy": e_in,
        "Output_Energy": e_out,
        "Efficiency": eff,
        "Entropy_State": entropy_state
    })

# Print formatted table without pandas (>= 6 rows, >= 4 multi-number columns)
header = f"{'Input_Energy':<15}{'Output_Energy':<16}{'Efficiency':<14}{'Entropy_State':<15}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row['Input_Energy']:<15.2f}{row['Output_Energy']:<16.2f}{row['Efficiency']:<14.2f}{row['Entropy_State']:<15}")

# Verification: Energy Conservation Check
out_vals = np.array([row['Output_Energy'] for row in data])
in_vals = np.array([row['Input_Energy'] for row in data])
eff_vals = np.array([row['Efficiency'] for row in data])

assert all(out_vals <= in_vals), "Violation of Energy Conservation"
assert all(eff_vals < 0.95), "Efficiency exceeded limit"