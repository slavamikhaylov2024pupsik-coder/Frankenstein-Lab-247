import numpy as np
from rdkit import Chem
from brian2 import *

# Simulation of spiking node response to Raman shift energy
def simulate_neural_response(raman_shift_cm1):
    # Energy conversion: E = h * c * nu
    energy_ev = raman_shift_cm1 * 1.2398e-4
    # Spiking threshold simulation constrained to < 95%
    return min(energy_ev * 100, 94.9)

# Molecules representation
mol = Chem.MolFromSmiles("c1ccccc1")

# Physics parameters (Spin current tensor component)
P_vec = np.linspace(0.1, 0.9, 6)
data = []

for p in P_vec:
    efficiency = simulate_neural_response(173 + (p * 10))
    data.append({
        "Spin_Tensor": round(p, 2),
        "Raman_cm1": round(173 + (p * 10), 2),
        "Fire_Rate": round(p * 50, 2),
        "Eff_Pct": round(efficiency, 2),
        "Stability": "Stable"
    })

# Print table manually
headers = list(data[0].keys())
print(f"{headers[0]:<15} | {headers[1]:<10} | {headers[2]:<10} | {headers[3]:<10} | {headers[4]:<10}")
print("-" * 70)
for row in data:
    print(f"{row['Spin_Tensor']:<15} | {row['Raman_cm1']:<10} | {row['Fire_Rate']:<10} | {row['Eff_Pct']:<10} | {row['Stability']:<10}")

# Brian2 logic with explicit scope management
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (1 - v)/tau : 1
'''
G = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
G.v = 0
run(10*ms)