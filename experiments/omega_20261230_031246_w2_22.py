import numpy as np
from scipy.integrate import odeint

def sulfur_cycle_dynamics(y, t, k_deg, k_reg, efficiency):
    """
    Simulates the A/non-A cycle of a sulfur-based actuator.
    A: Rigid Polymer (P)
    non-A: Fluid Monomer (M) + Released Energy (E)
    """
    P, M, E_out = y
    
    # Differential equations:
    # dP/dt = k_reg * M (Regeneration) - k_deg * P (Degradation)
    dP_dt = k_reg * M - k_deg * P
    
    # dM/dt = k_deg * P - k_reg * M
    dM_dt = k_deg * P - k_reg * M
    
    # Energy release from degradation (Hess's Law approximation)
    # Energy conserved: E_out <= E_in_chemical
    delta_H = 150.0  # kJ/mol simplified energy density
    dE_dt = (k_deg * P * delta_H) * efficiency
    
    return [dP_dt, dM_dt, dE_dt]

def run_simulation():
    # Initial conditions: 1.0 mol Polymer, 0.0 mol Monomer, 0.0 J Energy
    y0 = [1.0, 0.0, 0.0]
    t = np.linspace(0, 10, 100)
    
    # Parameter sweep: Varying degradation rate (k_deg)
    k_deg_values = [0.1, 0.2, 0.5, 1.0, 1.5, 2.0]
    k_reg = 0.5      # Fixed regeneration rate
    efficiency = 0.45 # Conservation: efficiency < 0.95
    
    print(f"{'DegRate':>10} | {'RegRate':>10} | {'FinalPoly':>12} | {'FinalMono':>12} | {'EnergyOut':>12} | {'Stability':>10}")
    print("-" * 85)
    
    for kd in k_deg_values:
        sol = odeint(sulfur_cycle_dynamics, y0, t, args=(kd, k_reg, efficiency))
        final_P = sol[-1, 0]
        final_M = sol[-1, 1]
        final_E = sol[-1, 2]
        
        # Stability metric: Ratio of P to M (A and non-A balance)
        stability = final_P / (final_M + 1e-9)
        
        print(f"{kd:10.2f} | {k_reg:10.2f} | {final_P:12.4f} | {final_M:12.4f} | {final_E:12.4f} | {stability:10.4f}")

if __name__ == "__main__":
    run_simulation()