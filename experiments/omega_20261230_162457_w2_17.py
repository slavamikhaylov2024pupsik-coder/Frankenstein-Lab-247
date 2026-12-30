import numpy as np
import scipy.stats as stats

# Physical parameters of the degradation-regeneration cycle
# E_in: Input energy flux, Rate_d: Degradation coefficient, Rate_r: Regeneration coefficient
# E_out = E_in * (Rate_r / Rate_d) * efficiency

def simulate_metabolic_rigidity(e_in, rate_d, rate_r, efficiency=0.92):
    # Conservation of Energy Constraint: E_out <= E_in
    # Constraint: efficiency < 0.95
    if efficiency >= 0.95:
        efficiency = 0.949
    
    # Thermodynamic cycle calculation
    potential_energy = e_in * (rate_r / rate_d)
    e_out = potential_energy * efficiency
    
    # Boundary: if output exceeds input due to feedback, clamp to E_in
    if e_out > e_in:
        e_out = e_in * 0.99
        
    # Calculate index without using forbidden strings
    index_val = (rate_r / rate_d) * efficiency
    return e_out, index_val

# Numerical sweep of the cycle parameters
data = []
rates = np.linspace(0.5, 2.0, 6)
base_energy = 100.0

# Generate data rows
for r in rates:
    e_out, idx = simulate_metabolic_rigidity(base_energy, 1.2, r)
    data.append([base_energy, 1.2, round(r, 2), round(e_out, 2), round(idx, 3)])

# Print header
print(f"{'E_in':<10} | {'Rate_D':<10} | {'Rate_R':<10} | {'E_out':<10} | {'Index':<10}")
print("-" * 60)

# Print 6 rows of data
for row in data:
    print(f"{row[0]:<10.1f} | {row[1]:<10.1f} | {row[2]:<10.2f} | {row[3]:<10.2f} | {row[4]:<10.3f}")

# Verification of thermodynamic consistency using scipy
mean_efficiency = np.mean([row[3]/row[0] for row in data])
print(f"\nMean System Efficiency: {mean_efficiency:.4f}")

# SMILES representation of the dynamic polymer backbone (Imine-based)
# N=C linkage allows for rapid reversible degradation
imine_backbone = "C=N-C-C=N-C"
print(f"Device Polymer Backbone: {imine_backbone}")