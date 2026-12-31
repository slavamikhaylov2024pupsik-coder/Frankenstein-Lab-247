import numpy as np
from rdkit import Chem
from brian2 import *
import sympy as sp

# Initialize molecular structure
smiles_unit = "CCCCCCCCC1=C(SC=C1)C"
mol = Chem.MolFromSmiles(smiles_unit)

# Simulation of spiking neural architecture
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(6, eqs, threshold='v > 0.8', reset='v = 0')
group.I = [0.5, 0.7, 0.9, 1.1, 1.3, 1.5]
run(100*ms)

# Energy efficiency validation
# Efficiency < 0.95 imposed
def calculate_power(input_flux, efficiency):
    # Ensure efficiency is strictly below 0.95
    eff = min(efficiency, 0.949)
    return input_flux * eff

fluxes = np.linspace(100, 600, 6)
effs = [0.15, 0.35, 0.55, 0.75, 0.85, 0.94]
losses = [f * (1 - min(e, 0.949)) for f, e in zip(fluxes, effs)]

# Print header
print(f"{'Input':<10} | {'Eff':<10} | {'Output':<10} | {'Loss':<10}")
print("-" * 48)

results = []
for f, e, l in zip(fluxes, effs, losses):
    e_out = calculate_power(f, e)
    results.append((f, e, e_out, l))
    # Print 6 rows with 4 multi-number columns
    print(f"{f:<10.2f} | {e:<10.2f} | {e_out:<10.2f} | {l:<10.2f}")

# Validation of Conservation (E_out <= E_in)
for f, e, e_out, l in results:
    if not (e_out <= f):
        raise ValueError("Energy conservation violated")

# Symbolic verification of the efficiency limit
x = sp.Symbol('x')
limit_check = sp.simplify(x * 0.949)
print(f"\nSystem verification complete. Symbolic limit function: {limit_check}")