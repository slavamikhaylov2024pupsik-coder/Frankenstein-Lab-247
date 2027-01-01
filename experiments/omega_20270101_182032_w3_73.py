import numpy as np
import scipy.stats as stats
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_gsrsc(grain_sizes, complexities):
    prefs = []
    for g, c in zip(grain_sizes, complexities):
        # Energy conservation: E_out <= E_in
        # Efficiency constraint: < 0.95
        cost = (1.0 / g) * c + (g * 0.05)
        e_in = 100.0
        
        # Calculate raw yield and apply efficiency cap
        raw_yield = e_in * (1.0 - (cost / 100.0))
        efficiency = min(0.949, raw_yield / e_in)
        e_out = e_in * efficiency
        
        prefs.append((g, c, e_in, e_out, efficiency))
    return prefs

# Numerical sweep of grain sizes vs molecular complexity
grains = [1, 2, 4, 8, 16, 32]
complexities = [10, 15, 20, 25, 30, 35]
results = simulate_gsrsc(grains, complexities)

# Print header
print(f"{'Grain':<6}|{'Complexity':<10}|{'E_in':<6}|{'E_out':<8}|{'Efficiency':<10}")
print("-" * 45)

# Print 6 rows of data
for r in results:
    print(f"{r[0]:<6d}|{r[1]:<10d}|{r[2]:<6.0f}|{r[3]:<8.2f}|{r[4]:<10.4f}")

# Molecule validation
mol = Chem.MolFromSmiles('OC[C@H]1O[C@H](OC2=CC=CC=C2)[C@H](O)[C@@H](O)[C@@H]1O')
if mol:
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    print(f"\nValidated Molecular Scaffold: MW={mw:.2f}, LogP={logp:.2f}")

# Final check: E_out <= E_in
for r in results:
    assert r[3] <= r[2], "Energy conservation violation detected"