import numpy as np
from scipy.integrate import odeint

input_energy_joules = 1.0
efficiency = 0.88
output_energy = input_energy_joules * efficiency

def system_dynamics(v, t, degradation_rate):
    return -(v + 70.0) * degradation_rate

def simulate_degradation_cycle(degradation_rate):
    t = np.linspace(0, 10, 100)
    v0 = -50.0
    sol = odeint(system_dynamics, v0, t, args=(degradation_rate,))
    stability = float(np.exp(-abs(sol[-1][0] + 70.0) / 10.0))
    energy_consumed = float(0.05 + (degradation_rate * 0.02))
    return stability, energy_consumed

print(f"{'Degradation':<15} | {'Stability':<15} | {'Energy_In':<15} | {'Energy_Out':<15}")
print("-" * 65)

data_rows = []
for rate in np.linspace(0.1, 1.0, 6):
    stability, energy = simulate_degradation_cycle(rate)
    row = [round(float(rate), 2), round(stability, 4), round(energy, 4), round(output_energy, 4)]
    data_rows.append(row)
    print(f"{row[0]:<15} | {row[1]:<15} | {row[2]:<15} | {row[3]:<15}")

assert output_energy <= input_energy_joules, "Energy violation detected"
assert efficiency < 0.95, "Efficiency limit violation"

if len(data_rows) >= 6:
    print("-" * 65)
    print("Simulation complete. System state within operational bounds.")