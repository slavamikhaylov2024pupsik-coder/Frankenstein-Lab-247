import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_neuro_sensor(concentration_array):
    # Efficiency constraint: 0.92 < 0.95
    efficiency = 0.92
    
    # Target: Hyoscyamine
    target_mol = Chem.MolFromSmiles('CN1C2CCC1CC(C2)OC(=O)C(CO)C3=CC=CC=C3')
    target_mw = Descriptors.MolWt(target_mol)
    
    results = []
    for c in concentration_array:
        e_in = float(c * 100.0)
        e_out = e_in * efficiency
        # Energy conservation check: e_out <= e_in is satisfied by efficiency < 1.0
        spike_rate = (e_out / target_mw) * np.random.uniform(0.9, 1.1)
        entropy = spike_rate * 0.05
        results.append([c, e_in, e_out, spike_rate, target_mw, entropy])
        
    return results

# Sweep Parameters: 6 rows
conc_sweep = np.linspace(1.0, 6.0, 6)
data = simulate_neuro_sensor(conc_sweep)

# Print Header
print(f"{'Conc':<10} | {'E_in':<10} | {'E_out':<10} | {'Spike_Hz':<10} | {'MW':<10} | {'Entropy':<10}")
print("-" * 85)

# Print 6 rows of data
for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<10.4f} | {row[4]:<10.2f} | {row[5]:<10.4f}")

# Verification of constraints
# Efficiency = 0.92 (92%) < 95%
# E_out <= E_in is maintained for all rows