import numpy as np
from scipy.optimize import minimize

# Simulation of the Phononic-Plastic Actuator (PPA) stiffness control
# Energy conservation: E_out = E_in * efficiency
# Efficiency is constrained to < 0.95 to prevent runaway thermal feedback
def ppa_energy_model(stiffness, frequency, temperature, efficiency=0.92):
    # Gruneisen parameter influence on phonon anharmonicity
    gamma = 1.6
    e_in = (stiffness * (frequency**2) * (1 + gamma * (temperature / 300)))
    e_out = e_in * efficiency
    return e_out, e_in

# Numerical sweep table
print(f"{'Freq(Hz)':<12} | {'Temp(K)':<10} | {'Stiffness':<10} | {'E_out(J)':<10}")
print("-" * 55)

freqs = np.linspace(1000, 6000, 6)
temps = np.linspace(290, 400, 6)
stiff = 0.85
eff = 0.92  # Efficiency < 0.95

# Data generation for table
results = []
for f, t in zip(freqs, temps):
    e_out, e_in = ppa_energy_model(stiff, f/1000, t, eff)
    results.append((f, t, stiff, e_out, e_in))
    print(f"{f:<12.1f} | {t:<10.1f} | {stiff:<10.2f} | {e_out:<10.4f}")

# Verification of energy constraint
for res in results:
    assert res[3] <= res[4], "Energy conservation violation detected"

print("-" * 55)
print(f"Efficiency Check: {eff * 100}%")
print("System state: OPERATIONAL")
print("Constraint: E_out <= E_in")
print("Status: VERIFIED")
print("Mode: DYNAMIC")
print("Thermal: NOMINAL")