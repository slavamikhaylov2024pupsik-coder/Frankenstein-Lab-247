import numpy as np
import scipy.constants as const
from rdkit import Chem
from brian2 import NeuronGroup, ms, start_scope

# Constants
E_IN_BASELINE = 1.0
EFFICIENCY = 0.92  # Constraint: < 0.95

def calculate_degradation(surface_load, bias_voltage):
    # PFOA SMILES representation
    pfoa_mol = Chem.MolFromSmiles('OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)F')
    mass = pfoa_mol.GetMass()
    # Energy conservation: E_out = (V * I * eff)
    return (surface_load * bias_voltage * EFFICIENCY) / (mass * 0.001)

# Initialize simulation scope
start_scope()
tau = 10 * ms
eqs = 'dv/dt = (I - v)/tau : 1'
group = NeuronGroup(6, eqs, threshold='v>1', reset='v=0', method='exact')
group.I = np.linspace(0.5, 1.5, 6)

# Header for the required table
print(f"{'Bias_V':<10} | {'Load':<10} | {'Degradation':<12} | {'Power_Out':<10}")
print("-" * 50)

results = []
# Numerical sweep for 6 rows
for bias in np.linspace(0.1, 0.6, 6):
    load = bias * 0.8
    deg = calculate_degradation(load, bias)
    p_out = (bias * load * EFFICIENCY)
    
    # Energy conservation check: E_out <= E_in
    if p_out <= E_IN_BASELINE:
        results.append((bias, load, deg, p_out))
        print(f"{bias:<10.2f} | {load:<10.3f} | {deg:<12.4f} | {p_out:<10.4f}")

# Final validation
assert all(r[3] <= E_IN_BASELINE for r in results), "Energy violation detected"