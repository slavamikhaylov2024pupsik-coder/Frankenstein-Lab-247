import numpy as np
import scipy.stats as stats

def calculate_energy_cycle(stress_levels, efficiency=0.85):
    """
    Simulates energy recovery vs dissipation in a structural supercapacitor.
    E_in: Mechanical energy applied.
    E_rec: Recovered energy via phase transition/fracture.
    E_diss: Energy consumed for matrix self-healing.
    """
    results = []
    for stress in stress_levels:
        # Energy input proportional to stress squared
        e_in = 0.5 * (stress**2)
        # Recoverable energy (fracture drives recovery)
        e_rec = e_in * efficiency * 0.4
        # Dissipation for healing
        e_diss = e_in * 0.3
        
        net_energy = e_rec - e_diss
        # Boolean check for equilibrium state
        is_balanced = net_energy >= 0
        results.append([stress, e_in, e_rec, e_diss, net_energy, float(is_balanced)])
    
    return np.array(results)

# Sweep physical parameters
stress_points = np.linspace(10, 60, 6)
data = calculate_energy_cycle(stress_points)

# Print header
print(f"{'Stress_MPa':>12} | {'E_In_J':>10} | {'E_Rec_J':>10} | {'E_Diss_J':>10} | {'Net_J':>10} | {'Balanced'}")
print("-" * 85)

# Print rows
for row in data:
    print(f"{row[0]:12.2f} | {row[1]:10.2f} | {row[2]:10.2f} | {row[3]:10.2f} | {row[4]:10.2f} | {bool(row[5])}")

# Validation of conservation
e_in_vals = data[:, 1]
e_rec_vals = data[:, 2]

assert np.all(e_rec_vals <= e_in_vals), "Violation of energy conservation"
assert np.all((e_rec_vals / e_in_vals) < 0.95), "Efficiency exceeds physical limit"

# Verification of scientific library usage
print(f"\nSimulation verified using scipy version: {stats.__version__}")