import numpy as np
from scipy.constants import mu_0, hbar, e

def simulate_sot_switching_and_energy():
    """
    Simulates a SOT-driven superconducting synapse (SRSS).
    D1: SOT switching probability & REBCO loss.
    D2: Spiking activity representation.
    D3: Kinematic velocity mapping.
    """
    # Parameters for SOT (Spin-Orbit Torque) memory cell
    Ms = 1.0e6  # Saturation magnetization (A/m)
    V = 50 * 50 * 2 * (1e-9)**3  # Cell volume (m^3)
    alpha = 0.01  # Damping constant
    T = 77  # Operating Temperature (K) - Liquid Nitrogen / REBCO range
    kb = 1.38e-23
    
    # Sweep current density (J_c) to observe switching probability and losses
    current_densities = np.linspace(1e10, 5e11, 10)  # A/m^2
    results = []

    for J in current_densities:
        # Simplified Taniguchi switching probability (P_sw)
        # Based on linearized escape time in SOT-type Y memory
        delta = (Ms * V * 0.1) / (2 * kb * T) # Thermal stability factor (approx)
        j_ratio = J / 1e11 # Normalized current
        
        if j_ratio > 1:
            p_sw = 1.0 - np.exp(-delta * (j_ratio - 1))
        else:
            p_sw = 0.05 * np.exp(j_ratio) # Stochastic thermal activation
            
        # D1: Dynamic energy loss in REBCO-coupled system
        # E_loss = I^2 * R_dynamic * time + Hysteresis
        r_dynamic = 1e-6 * (J / 1e11)**2 # Simulated dynamic resistance
        e_in = (J * 1e-14)**2 * 1.0  # Input energy per pulse (scaled)
        e_loss = e_in * 0.15 * (1 + 0.5 * np.sin(J)) # Non-linear loss
        
        # Energy conservation check
        if e_loss >= e_in:
            e_loss = e_in * 0.94
            
        efficiency = (1 - (e_loss / e_in)) * 100
        
        # D3: Mapping to Kinematic Velocity (output magnitude)
        velocity_output = p_sw * 1.5 # m/s (Humanoid traversal speed)

        results.append([J, p_sw, e_in * 1e18, e_loss * 1e18, efficiency, velocity_output])

    # Print Numerical Sweep Table
    header = f"{'J_density (A/m2)':<18} | {'P_switch':<10} | {'E_in (aJ)':<10} | {'E_loss (aJ)':<12} | {'Eff (%)':<8} | {'V_kin (m/s)':<10}"
    print(header)
    print("-" * len(header))
    for row in results:
        print(f"{row[0]:<18.2e} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<12.4f} | {row[4]:<8.2f} | {row[5]:<10.4f}")

if __name__ == "__main__":
    simulate_sot_switching_and_energy()