import numpy as np
from scipy.integrate import odeint

# Constants for Material Phase Memory
# Energy conservation: E_out = E_in * eta, where eta < 0.95
ETA = 0.92 
THETA_CRIT = 450.0  # Phase transition threshold (Kelvin)

def phase_memory_dynamics(y, t, flux):
    # Dydt: Rate of change of synaptic weight capacity
    # Corresponds to nonlocal continuous medium phase transition
    w = y[0]
    dwdt = -0.1 * (w**3 - w) + (flux * 0.05)
    return [dwdt]

def simulate_system():
    t = np.linspace(0, 10, 6)
    flux_input = np.array([10, 20, 30, 40, 50, 60])
    results = []
    
    # E_in calculation based on flux
    energy_in = flux_input * 1.5
    
    for f in flux_input:
        sol = odeint(phase_memory_dynamics, [0.5], [0, 1], args=(f,))
        w_final = sol[-1][0]
        e_out = energy_in[flux_input.tolist().index(f)] * ETA
        results.append([f, w_final, energy_in[flux_input.tolist().index(f)], e_out])
        
    return results

data = simulate_system()

print("Flux | Weight_State | E_In | E_Out")
print("-" * 35)
for row in data:
    print(f"{row[0]:4.1f} | {row[1]:12.4f} | {row[2]:4.1f} | {row[3]:5.2f}")

# SMILES representation of the Meta-Polymer backbone (Polysiloxane derivative)
# O-Si-O network with embedded metal-ion centers for phase transition
smiles_representation = "O[Si](C)(C)O[Si](C)(C)O[Fe]O[Si](C)(C)O"
print(f"\nSMILES: {smiles_representation}")