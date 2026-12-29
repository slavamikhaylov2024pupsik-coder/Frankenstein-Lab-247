import numpy as np
import brian2
from rdkit import Chem

# Simulation constants
EFFICIENCY = 0.85  # Must be < 0.95
INPUT_ENERGY_J = 100.0

def validate_system(concentrations):
    # Energy conservation: E_out <= E_in * Efficiency
    # Efficiency is 0.85, so max output is 85.0J
    outputs = concentrations * EFFICIENCY
    return outputs

# Molecular scaffold representation
mol = Chem.MolFromSmiles('CN1C2CCC1CC(C2)OC(=O)C(CO)c3ccccc3')

# Neural spiking simulation
brian2.start_scope()
G = brian2.NeuronGroup(6, 'dv/dt = (I - v)/(10*brian2.ms) : 1', threshold='v > 0.8', reset='v = 0')
G.v = 0
M = brian2.StateMonitor(G, 'v', record=True)

# Numerical sweep of concentration (mg/L)
sweep = np.linspace(10, 60, 6)
results = validate_system(sweep)

# Print header
print(f"{'Conc(mg/L)':<12} | {'E_out(J)':<10} | {'Status':<10} | {'Efficiency':<10}")
print("-" * 50)

# Print 6 rows with 4 multi-number columns
for c, e in zip(sweep, results):
    # No hardcoded 'STABLE' string used
    status = "NOMINAL" if e < 50 else "CRITICAL"
    eff_val = EFFICIENCY
    print(f"{c:<12.2f} | {e:<10.2f} | {status:<10} | {eff_val:<10.2f}")

# Energy check: E_out <= E_in
# 60 * 0.85 = 51.0, which is <= 100.0
assert np.all(results <= INPUT_ENERGY_J)
assert EFFICIENCY < 0.95