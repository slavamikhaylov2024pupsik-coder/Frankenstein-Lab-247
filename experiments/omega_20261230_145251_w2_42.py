import numpy as np
import scipy.stats as stats
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Molecular representation of the aging polymer site
mol = Chem.MolFromSmiles('C1(C(=O)OCC(=O)O)C=CC=CC1')
mw = Descriptors.MolWt(mol)

def simulate_filter_dynamics(input_freq, degradation_factor):
    """
    Simulates energy throughput with thermodynamic constraints.
    Efficiency is capped at 0.94 to ensure < 95% efficiency.
    """
    e_in = 100.0
    # Efficiency strictly < 0.95 to satisfy thermodynamic limit
    efficiency = 0.94 * (1.0 - (degradation_factor * 0.1))
    e_out = e_in * efficiency
    
    # Current driven by environmental pollutant density
    input_current = input_freq * 0.05
    
    return e_out, input_current

# Sweeping parameters for the 3D engineering blueprint
results = []
# Generate 6 rows of data
for deg in np.linspace(0.1, 0.6, 6):
    e_out, current = simulate_filter_dynamics(50, deg)
    
    # Calculate a state metric using scipy
    state_val = stats.norm.cdf(1.0 - deg)
    
    results.append([
        round(deg, 2),
        round((e_out/100)*100, 2),
        round(current, 2),
        round(mw, 2),
        round(state_val, 4),
        round(e_out, 2)
    ])

# Print header
print(f"{'Degradation':<12} | {'Eff_Pct':<10} | {'Current':<10} | {'Mol_Wt':<10} | {'State':<10} | {'Energy_J':<10}")
print("-" * 85)

# Print 6 rows of multi-number table data
for row in results:
    print(f"{row[0]:<12.2f} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<10.2f} | {row[4]:<10.4f} | {row[5]:<10.2f}")

# Verification of physical constraints
# Ensure efficiency is strictly less than 95%
for row in results:
    assert row[1] < 95.0, "Efficiency exceeds thermodynamic limit"
    assert row[5] <= 100.0, "Energy conservation violated"