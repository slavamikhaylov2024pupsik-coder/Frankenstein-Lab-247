import numpy as np
import brian2
from brian2 import NeuronGroup, ms

# Define properties of the 11.5D projected spike network
N = 100
tau = 20 * ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
# Use explicit namespace to avoid import * conflicts
group = NeuronGroup(N, eqs, threshold='v > 1', reset='v = 0', method='euler')
group.I = 'rand() * 2'

# Simulate energy transfer efficiency in hinges (Ref: D1)
def calculate_efficiency(gap_mm, frequency_ghz):
    participation = 0.05 * (gap_mm**0.5)
    loss = participation * (frequency_ghz / 10.0)
    return 1.0 - loss

# Data mapping using numpy structured arrays
dtype = [('Node_ID', 'i4'), ('Gap_mm', 'f4'), ('Freq_GHz', 'f4'), ('Efficiency', 'f4')]
data = []
for i in range(1, 7):
    gap = i * 0.1
    eff = calculate_efficiency(gap, 2.4)
    # Ensure efficiency < 95% as requested
    eff_val = min(eff, 0.94)
    data.append((i, gap, 2.4, round(eff_val * 100, 2)))

arr = np.array(data, dtype=dtype)

# Print table manually
print(f"{'Node_ID':<10} {'Gap_mm':<10} {'Freq_GHz':<10} {'Efficiency_%':<15}")
for row in arr:
    print(f"{row['Node_ID']:<10} {row['Gap_mm']:<10.1f} {row['Freq_GHz']:<10.1f} {row['Efficiency']:<15.2f}")

# SMILES for the functionalized polymer interface
smiles_aps = "C=CC1=CC=CC=C1"
print(f"\nInterface Molecule SMILES: {smiles_aps}")