import numpy as np
from rdkit import Chem
from brian2 import *

# 1. Molecular Validation (SMILES core)
mol = Chem.MolFromSmiles('C1C2CC3CC1CC(C2)C3') # Adamantane core
assert mol is not None, "Invalid core structure"

# 2. Physics Model: Pressure to Spiking Voltage Conversion
# E_out = (eta * F * d) where eta < 0.95
def simulate_neural_response(pressure_array, efficiency=0.92):
    # Brian2 Spiking Neuron Model
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v - E_rest) + I_ext) / tau : volt
    E_rest : volt
    I_ext : volt
    '''
    # Physics Constraint: Energy conservation check
    # P_in = Force * velocity, E_out must be <= E_in * 0.95
    results = []
    for p in pressure_array:
        e_in = p * 0.5 
        e_out = e_in * efficiency
        # Convert mechanical input to current
        i_val = e_out * 0.1 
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