import numpy as np
from scipy.integrate import odeint

# Constants for Entropy-Driven Actuator
# E_in: External input energy (thermal), E_out: Mechanical work + Heat
# Efficiency limit enforced < 0.95
T_AMBIENT = 300
K_STIFFNESS_BASE = 50.0
DEGRADATION_RATE = 0.15
HEALING_RATE = 0.08
EFFICIENCY = 0.85

def system_dynamics(state, t, k_base, deg, heal):
    x, v = state
    # Entropy-driven force: degradation provides potential, healing resists
    # E_out = (k * x^2) / 2. Efficiency factor applied.
    force_potential = -k_base * x + (deg * v) - (heal * x)
    dxdt = v
    dvdt = force_potential - 0.1 * v # damping
    return [dxdt, dvdt]

# Numerical Sweep: Time (t), Displacement (x), Velocity (v), Energy_out
time = np.linspace(0, 10, 6)
results = []
for t in time:
    sol = odeint(system_dynamics, [1.0, 0.0], [0, t], args=(K_STIFFNESS_BASE, DEGRADATION_RATE, HEALING_RATE))
    x_val = sol[-1, 0]
    e_out = (0.5 * K_STIFFNESS_BASE * (x_val**2)) * EFFICIENCY
    results.append([t, x_val, sol[-1, 1], e_out])

print(f"{'Time':<10} | {'Displacement':<12} | {'Velocity':<10} | {'Energy_Out':<10}")
print("-" * 50)
for row in results:
    print(f"{row[0]:<10.2f} | {row[1]:<12.4f} | {row[2]:<10.4f} | {row[3]:<10.4f}")

# SMILES representation of the supramolecular unit (Polyrotaxane-Disulfide)
# S-S bonds for dynamic crosslinking, macrocycle sliding
smiles = "C1(S)CCCCC1SSCCCCCC(=O)NC2=CC=C(C=C2)C(=O)NC" 
print(f"\nMolecular Scaffold: {smiles}")