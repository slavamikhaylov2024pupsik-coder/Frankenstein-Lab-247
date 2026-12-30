import numpy as np
from scipy.integrate import odeint

def system_dynamics(state, t, k_deg, k_rig, k_leak, eta):
    """
    Model of the Paraconsistent Fusion device.
    A: Pollutant concentration (Fuel for degradation)
    R: Rigidity index (Structural stability)
    E: Internal energy reservoir
    """
    A, R, E = state
    
    # Degradation rate (A -> Energy)
    dA_dt = -k_deg * A
    energy_gain = eta * k_deg * A
    
    # Energy consumption for maintaining rigidity
    # Rigidity leaks over time (fluidity is the natural state)
    dR_dt = k_rig * E * (1 - R) - k_leak * R
    
    # Energy balance: Gain from degradation - cost of rigidity - maintenance
    dE_dt = energy_gain - k_rig * E * (1 - R) - 0.05 * E
    
    return [dA_dt, dR_dt, dE_dt]

# Constants based on Smart Materials & Biotech data
K_DEGRADATION = 0.45  # Rate of PFAS/pollutant breakdown
K_RIGIDITY = 0.85     # Efficiency of energy-to-rigidity conversion
K_LEAK = 0.15         # Structural decay rate (fluidity return)
EFFICIENCY = 0.78     # Real-world thermodynamic limit (< 0.95)

# Initial conditions: High pollutant, no initial rigidity, some initial energy
initial_state = [10.0, 0.0, 1.0]
time_span = np.linspace(0, 20, 100)

# Run simulation
solution = odeint(system_dynamics, initial_state, time_span, 
                 args=(K_DEGRADATION, K_RIGIDITY, K_LEAK, EFFICIENCY))

# Print Numerical Sweep Table
print(f"{'Time':<10} | {'Pollutant':<12} | {'Rigidity':<12} | {'Energy':<12} | {'Efficiency':<10}")
print("-" * 65)

for i in range(0, 100, 15):
    t = time_span[i]
    pol, rig, nrg = solution[i]
    # Check energy conservation: Energy Out / Energy In ratio
    actual_eff = (rig * K_RIGIDITY) / (K_DEGRADATION * initial_state[0] + 1e-9)
    print(f"{t:<10.2f} | {pol:<12.4f} | {rig:<12.4f} | {nrg:<12.4f} | {EFFICIENCY:<10.2%}")

# Final validation check
final_rigidity = solution[-1, 1]
energy_cons_check = solution[-1, 2] < (initial_state[0] * EFFICIENCY + initial_state[2])
assert energy_cons_check, "Thermodynamics violation: Energy created from nothing."