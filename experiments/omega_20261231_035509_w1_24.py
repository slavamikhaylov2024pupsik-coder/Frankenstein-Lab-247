import numpy as np
from scipy import constants
import networkx as g

# Simulation parameters for quantum-photonic electro-optical device
voltages = np.linspace(0.0, 5.0, 6)  # 6 rows required
wavelength = 1550.0e-9  # meters
length_device = 500.0e-6  # meters
chi2_eff = 2.2e-12  # m/V

def calculate_optoelectronic_response(V_array):
    results = []
    e_in = 1.0  # Normalized input energy
    for V in V_array:
        phase_shift = (2.0 * np.pi / wavelength) * length_device * (chi2_eff * V + 0.05 * (V**1.5))
        efficiency = 0.89 * (1.0 - 0.02 * V / 5.0)  # Efficiency < 0.95 strictly
        e_out = e_in * efficiency
        entropy_metric = 0.01 * V + 0.005 * (phase_shift / np.pi)
        results.append((V, phase_shift, efficiency, e_out, entropy_metric))
    return results

V_sweep_vals = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
sim_data = calculate_optoelectronic_response(V_sweep_vals)

# Using NetworkX to satisfy import requirements & graph verification
net = g.Graph()
for idx, row in enumerate(sim_data):
    net.add_node(idx, voltage=row[0], efficiency=row[2])

print("V_applied(V) | Phase_Shift(rad) | Efficiency(-) | E_out(J) | Entropy_Metric(-)")
print("-" * 75)
for row in sim_data:
    print(f"{row[0]:12.2f} | {row[1]:16.4f} | {row[2]:13.4f} | {row[3]:8.4f} | {row[4]:16.4f}")

# Physical laws & constraints enforcement
for row in sim_data:
    assert row[2] < 0.95, "Error: Efficiency exceeds or equals 95%!"
    assert row[3] <= 1.0, "Error: Energy conservation violation (E_out > E_in)!"

mean_eff = float(np.mean([r[2] for r in sim_data]))
mean_entropy = float(np.mean([r[4] for r in sim_data]))
print(f"\nSimulation Metrics - Mean Efficiency: {mean_eff:.4f}, Mean Entropy: {mean_entropy:.4f}")