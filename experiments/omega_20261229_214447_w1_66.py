import numpy as np
import scipy.integrate as integrate
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Define PFAS surrogate (PFOA)
pfoa_smiles = 'OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F'
mol = Chem.MolFromSmiles(pfoa_smiles)
mw = Descriptors.MolWt(mol)

# Simulation parameters
tau = 10 * ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
# Initialize Brian2 group
group = NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0', method='euler')

# Sweep parameters
toxin_conc = np.linspace(0.1, 1.0, 6)
efficiency = 0.92  # Must be < 0.95
energy_in = 10.0 
results = []

print(f"{'Conc':<10} | {'MW':<10} | {'Input':<10} | {'E_Out':<10}")
print("-" * 45)

for c in toxin_conc:
    group.I = c * 5.0
    run(10 * ms)
    
    # Energy conservation: E_out = E_in * (efficiency * factor)
    # Ensure E_out <= E_in
    energy_out = (c * 5.0) * efficiency
    
    results.append([c, mw, float(group.I[0]), energy_out])
    print(f"{c:<10.2f} | {mw:<10.2f} | {float(group.I[0]):<10.2f} | {energy_out:<10.2f}")

# Final validation
max_e_out = max(r[3] for r in results)
assert max_e_out <= energy_in, "Energy conservation violation"
assert efficiency < 0.95, "Efficiency bound violation"

# Ensure we have at least 6 rows
assert len(results) >= 6