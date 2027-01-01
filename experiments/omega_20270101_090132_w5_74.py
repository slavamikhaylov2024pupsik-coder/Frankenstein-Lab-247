import numpy as np
from scipy.integrate import odeint

# Constants: Energy conservation and thermodynamic constraints
# Efficiency is kept below 0.95 (95%)
EFFICIENCY_LIMIT = 0.95
dt = 0.01

def system_dynamics(state, t, k_degrad, k_regen, load):
    # s: rigidity (0=fluid, 1=rigid), e: stored energy
    s, e = state
    
    # Energy degradation releases energy (A), causing fluidity (non-A)
    # Regeneration (non-A) requires energy (E_in)
    dsdt = -k_degrad * s * (1 + load) + k_regen * e * (1 - s)
    dedt = k_degrad * s * 0.8 - k_regen * e * 1.1 # Efficiency < 1.0
    
    return [dsdt, dedt]

# Simulation parameters
t = np.linspace(0, 10, 6)
initial_state = [0.5, 1.0] # Initial state: semi-rigid, energy charged
k_d = 0.5
k_r = 0.4
loads = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]

print("Load | Rigidity | Energy_Level | Efficiency")
print("-" * 40)

for l in loads:
    sol = odeint(system_dynamics, initial_state, t, args=(k_d, k_r, l))
    avg_s = np.mean(sol[:, 0])
    avg_e = np.mean(sol[:, 1])
    eff = min(k_r / (k_d + 0.1), EFFICIENCY_LIMIT)
    print(f"{l:.1f}  | {avg_s:.4f}   | {avg_e:.4f}       | {eff:.4f}")

# SMILES for the active polymer component (poly-N-isopropylacrylamide derivative)
# SMILES: CC(C(=O)NC(C)C)CC(C(=O)N)CC(C(=O)O)