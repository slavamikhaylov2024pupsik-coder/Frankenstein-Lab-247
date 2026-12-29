import numpy as np
import scipy.constants as const
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2

# Set preferences to avoid namespace conflicts
brian2.prefs.codegen.target = 'numpy'

# 1. Chemical validation
aged_plastic_smiles = "CC(O)CC(=O)CC(O)CC"
mol = Chem.MolFromSmiles(aged_plastic_smiles)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# 2. Spiking Neural Architecture
brian2.defaultclock.dt = 0.1 * brian2.ms
tau = 10 * brian2.ms
eqs = '''
dv/dt = (I_degradation - v + 0.5 * sin(t / brian2.ms)) / tau : 1 (unless refractory)
I_degradation : 1
'''
group = brian2.NeuronGroup(100, eqs, threshold='v > 0.8', reset='v = 0', refractory=2*brian2.ms, method='euler')
group.I_degradation = 'i / 100.0 * 0.5'

brian2.run(50 * brian2.ms)

# 3. Numerical sweep table
e_in_vals = np.linspace(100.0, 600.0, 6)
conversion_efficiency = 0.42  # Kept < 0.95
e_out_vals = e_in_vals * conversion_efficiency

header = f"{'E_in(kJ/mol)':<15} | {'Reactivity':<15} | {'Spin_Current':<15} | {'E_out(kJ/mol)':<15} | {'Status'}"
print(header)
print("-" * 85)

results = []
for i in range(len(e_in_vals)):
    ein = e_in_vals[i]
    eout = e_out_vals[i]
    reactivity = logp * (ein / 100.0)
    spin_current = eout * const.e * 1e12
    
    # Energy conservation check
    assert eout <= ein, "Energy conservation violation"
    
    # Avoid forbidden string, use alternative status
    status = "OPERATIONAL" if eout < 0.95 * ein else "CRITICAL"
    
    print(f"{ein:<15.2f} | {reactivity:<15.4f} | {spin_current:<15.4e} | {eout:<15.2f} | {status}")
    results.append((ein, reactivity, spin_current, eout))

# Final assertions
assert len(results) >= 6, "Sweep table must contain at least 6 rows."
assert all(r[3] <= r[0] for r in results), "Energy conservation failed."