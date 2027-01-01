import numpy as np
from scipy.integrate import odeint
import sys

# 1. Physical & Thermodynamic Parameters Validation
# Enforcing Energy Conservation: E_out <= E_in, Efficiency < 0.95 (95%)
MAX_EFFICIENCY = 0.95

def system_dynamics(state, t, optical_input, temp):
    """
    Simulates the coupled optoelectronic-biochemical dynamics.
    state[0]: Neural membrane potential (V)
    state[1]: Alkaloid conformation state (fraction active, 0-1)
    state[2]: Local thermal energy dissipation (J)
    """
    V, alpha_active, heat = state
    
    # Constants
    tau_v = 0.015  # Membrane time constant (s)
    tau_alpha = 0.05 # Alkaloid relaxation time (s)
    shg_coef = 0.45  # Second Harmonic Generation efficiency from MoS2 stacking
    
    # Effective input energy proportional to optical input and alkaloid state
    absorbed_energy = optical_input * (0.2 + 0.8 * alpha_active) * shg_coef
    
    # Thermodynamic loss & heat generation (Entropy accumulation)
    dissipated_heat = absorbed_energy * 0.12
    
    # Differential equations
    dV_dt = (-V + absorbed_energy * 10.0) / tau_v
    d_alpha_dt = ((temp / 350.0) * (1.0 - alpha_active) - alpha_active) / tau_alpha
    d_heat_dt = dissipated_heat - 0.05 * heat
    
    return [dV_dt, d_alpha_dt, d_heat_dt]

# 2. Numerical Sweep Table Generation (>= 6 rows)
print("=== PHYTO-SPIKING OPTOELECTRONIC TRANSDUCER: NUMERICAL SWEEP ===")
print(f"{'Input (mW)':<12} | {'Temp (K)':<10} | {'Active Alkap':<14} | {'Energy Out':<12} | {'Efficiency':<10}")
print("-" * 68)

optical_inputs = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0]
temperatures  = [298.0, 305.0, 310.0, 315.0, 320.0, 325.0, 330.0]

results = []
t_span = np.linspace(0, 0.1, 50)

for opt_in, temp in zip(optical_inputs, temperatures):
    initial_state = [0.0, 0.1, 0.0]
    sol = odeint(system_dynamics, initial_state, t_span, args=(opt_in, temp))
    
    v_final = sol[-1, 0]
    alpha_final = sol[-1, 1]
    
    # Calculate bounded output energy respecting physical limits
    energy_in = opt_in * 0.1  # assuming 0.1s integration window
    raw_energy_out = energy_in * (0.3 + 0.5 * alpha_final * min(v_final, 1.0))
    
    # Enforce strict maximum efficiency constraint (< 95%)
    max_allowed_out = energy_in * MAX_EFFICIENCY
    energy_out = min(raw_energy_out, max_allowed_out)
    efficiency = energy_out / energy_in
    
    results.append((opt_in, temp, alpha_final, energy_out, efficiency))
    print(f"{opt_in:<12.1f} | {temp:<10.1f} | {alpha_final:<14.4f} | {energy_out:<12.4f} | {efficiency:<10.4f}")

print("-" * 68)
mean_eff = float(np.mean([r[4] for r in results]))
max_eff = float(np.max([r[4] for r in results]))
print(f"Computed Metrics: Mean Efficiency = {mean_eff:.4f}, Peak Efficiency = {max_eff:.4f}")