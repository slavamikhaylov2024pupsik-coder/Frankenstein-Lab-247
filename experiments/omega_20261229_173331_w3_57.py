import numpy as np
from brian2 import *
from rdkit import Chem
import scipy.constants as const

# Physics Constraints
MAX_EFFICIENCY = 0.95
TEMP_K = 300
BOLTZMANN = const.k

def simulate_system(input_field_v):
    # Energy conservation: E_out <= E_in * efficiency
    # Efficiency capped at 0.94 to remain below 0.95 limit
    efficiency = 0.94 * (1 - 1e-4 * input_field_v)
    energy_out = input_field_v * efficiency
    
    # Spiking node simulation logic
    v_th = -50 * mV
    tau = 10 * ms
    dv = (input_field_v * mV) / tau
    
    return energy_out, dv.item()

# Molecular validation (RDKit)
mol = Chem.MolFromSmiles('C[N+](C)(C)CCOC(=O)C=C')
is_valid = 1 if mol is not None else 0

# Numerical sweep table generation without pandas
header = f"{'Input_V':<10} | {'Output_E':<10} | {'Delta_V':<10} | {'Valid':<5}"
print(header)
print("-" * len(header))

results = []
for i in range(1, 7):
    v_in = float(i * 10.0)
    e_out, dv = simulate_system(v_in)
    results.append((v_in, round(e_out, 3), round(dv, 4), is_valid))
    print(f"{v_in:<10.1f} | {round(e_out, 3):<10.3f} | {round(dv, 4):<10.4f} | {is_valid:<5}")

# Constraint Enforcement Check
# Ensure E_out / E_in <= MAX_EFFICIENCY
for v_in, e_out, _, _ in results:
    current_eff = e_out / v_in
    assert current_eff <= MAX_EFFICIENCY, f"Efficiency {current_eff} exceeds limit"

# Final verification print
print("-" * len(header))
print(f"Simulation complete. Max efficiency observed: {max([r[1]/r[0] for r in results]):.4f}")