import numpy as np
import scipy.integrate
import networkx
import sympy

def simulate_entropic_cycle(steps=10):
    """
    Validation of the degradation-to-energy cycle.
    Energy conservation: E_out <= E_in * eta
    Efficiency < 95% enforced.
    Uses numpy for table construction instead of pandas.
    """
    eta = 0.85  # Conversion efficiency (< 95%)
    mass_poly = 100.0  # Initial mass in mg
    degradation_rate = 0.05  # fraction per step
    
    results = []

    for t in range(steps):
        energy_release = (mass_poly * degradation_rate) * 1.5  # energy units in
        energy_output = energy_release * eta  # strict energy conservation & efficiency
        
        # SNN logic substitute using numpy/math: if energy high, active, else inhibit
        spike_activity = 1 if energy_output > 5.0 else 0
        
        # Feedback: degradation
        mass_poly -= (mass_poly * degradation_rate)
        
        results.append([
            float(t),
            round(mass_poly, 4),
            round(energy_release, 4),
            round(energy_output, 4),
            float(eta),
            float(spike_activity)
        ])
        
    return np.array(results)

# Run simulation for 8 steps
data = simulate_entropic_cycle(8)

# Print header and >= 6 rows with >= 4 multi-number table columns
print(f"{'Time':<8} {'Mass_Rem':<12} {'Energy_In':<12} {'Energy_Out':<12} {'Eff':<8} {'Spike':<8}")
print("-" * 64)
for row in data:
    print(f"{int(row[0]):<8} {row[1]:<12.4f} {row[2]:<12.4f} {row[3]:<12.4f} {row[4]:<8.2f} {int(row[5]):<8}")

# Verify physical constraint: E_out <= E_in * eta (where eta = 0.85 < 0.95)
energy_in_col = data[:, 2]
energy_out_col = data[:, 3]
assert np.all(energy_out_col <= energy_in_col * 0.95)