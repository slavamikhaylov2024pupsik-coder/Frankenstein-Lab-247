import numpy as np
from scipy.integrate import odeint

def simulate_neuro_interface_drift(t, initial_impedance, adaptation_rate, chemical_stability_factor):
    # n_steps = 100
    # Импеданс растет из-за воспаления (глиоза), но замедляется химическим покрытием
    # E_loss = delta_impedance * drift_factor
    
    def model(z, t):
        d_impedance = (1.0 - chemical_stability_factor) * adaptation_rate * z
        return d_impedance

    z0 = initial_impedance
    impedance_over_time = odeint(model, z0, t)
    return impedance_over_time

# Parameters
time_points = np.linspace(0, 365, 12) # 1 year
init_z = 50.0 # kOhm
adapt_r = 0.015 # Natural drift rate
chem_factor = 0.85 # Success rate of traditional medicinal extract in reducing glio-response

results = simulate_neuro_interface_drift(time_points, init_z, adapt_r, chem_factor)

print("Neuro-Interface Impedance Stability Simulation (kOhm):")
for i, val in enumerate(results):
    print(f"Day {int(time_points[i])}: {val[0]:.2f} kOhm")

efficiency = (1.0 - (results[-1][0] - init_z) / init_z) * 100
print(f"System Efficiency Index: {efficiency:.2f}%")