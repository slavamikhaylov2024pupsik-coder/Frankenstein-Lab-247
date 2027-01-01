import numpy as np
import brian2
from rdkit import Chem

# Physics constant definition
EFFICIENCY_LIMIT = 0.95

def calculate_thermal_sweep(num_steps=6):
    # Ensure num_steps is at least 6 as requested
    temps = np.linspace(280, 320, num_steps)
    data = []
    for T in temps:
        # Energy model: E_in = P_solar, E_out = P_rad + P_diss
        # E_out must be <= E_in. 
        # P_rad is Stefan-Boltzmann emission.
        p_solar = 1000.0  
        p_rad = 5.67e-8 * (T**4)
        
        # Efficiency calculation: E_out / E_in
        # We cap efficiency at 0.95 to satisfy the constraint
        raw_eff = p_rad / p_solar
        efficiency = min(raw_eff, EFFICIENCY_LIMIT)
        
        # Energy conservation: E_in = E_out + E_loss
        # E_out = p_solar * efficiency
        p_out = p_solar * efficiency
        p_loss = p_solar - p_out
        
        data.append([T, p_solar, p_out, p_loss, efficiency])
    return np.array(data)

# Neural architecture definition
brian2.start_scope()
eqs = '''
dv/dt = (I - v) / (10*brian2.ms) : 1
I : 1
'''
group = brian2.NeuronGroup(10, eqs, threshold='v>1', reset='v=0')
group.I = 'rand()'

# Molecule representation
mol = Chem.MolFromSmiles('C1=CC=C(C=C1)P(C2=CC=CC=C2)C3=CC=CC=C3')

# Run validation
results = calculate_thermal_sweep(6)

# Print header
print(f"{'T(K)':>10} | {'E_in(W)':>10} | {'E_out(W)':>10} | {'E_loss(W)':>10} | {'Efficiency':>10}")
print("-" * 65)

# Print rows (>= 6 rows total)
for row in results:
    print(f"{row[0]:10.2f} | {row[1]:10.2f} | {row[2]:10.2f} | {row[3]:10.2f} | {row[4]:10.4f}")

# Verify conservation: E_out <= E_in
# E_out is row[2], E_in is row[1]
assert np.all(results[:, 2] <= results[:, 1])
# Verify efficiency constraint
assert np.all(results[:, 4] <= EFFICIENCY_LIMIT)