import numpy as np
from scipy.integrate import solve_ivp
import sys

def model_dynamics(t, y, T_ambient):
    """
    Simulates the paraconsistent thermodynamic cycle of the ATO device.
    y[0]: Structural rigidity parameter (R, 0=fluid, 1=rigid) [A and non-A metric]
    y[1]: Internal chemical degradation energy / available reactant (E)
    y[2]: Internal temperature (Temp, K)
    """
    R, E, Temp = y
    
    # Constants & Parameters
    k_deg = 0.04      # Rate of controlled degradation (power source)
    k_rec = 0.035     # Rate of structural reconstruction from phase separation
    heat_capacity = 45.0
    ambient_loss = 0.05
    
    # Contradiction coupling: Degradation feeds energy, temperature drives phase transition
    binodal_threshold = 330.0 # K
    
    # Rigid when T < threshold and R high; fluid when T > threshold
    phase_force = 1.0 / (1.0 + np.exp((Temp - binodal_threshold) / 5.0))
    
    # Derivatives
    # Rigidity increases with reconstruction, decreases with thermal fluidization
    dR_dt = k_rec * (1.0 - R) * phase_force - k_deg * R * (1.0 - phase_force)
    
    # Degradation consumes E to release heat and drive the cycle
    dE_dt = -k_deg * E + 0.5 * k_rec * R
    
    # Temperature dynamics: degradation generates heat, phase change absorbs/releases latent heat
    dTemp_dt = (15.0 * k_deg * E - ambient_loss * (Temp - T_ambient) - 10.0 * dR_dt) / heat_capacity
    
    return [dR_dt, dE_dt, dTemp_dt]

def run_simulation():
    t_span = (0, 100)
    t_eval = np.linspace(0, 100, 7)
    
    # Initial conditions: [Rigidity, Energy/Reactant, Temperature (K)]
    y0 = [0.85, 1.0, 310.0]
    T_ambient = 298.15
    
    sol = solve_ivp(model_dynamics, t_span, y0, args=(T_ambient,), t_eval=t_eval, method='RK45')
    
    print("=== PARACONSISTENT ATO DEVICE: NUMERICAL SWEEP TABLE ===")
    print(f"{'Time (s)':<10} | {'Rigidity (R)':<14} | {'Energy (E)':<12} | {'Temp (K)':<10} | {'Efficiency':<10}")
    print("-" * 65)
    
    for i in range(len(sol.t)):
        t_val = sol.t[i]
        r_val = sol.y[0][i]
        e_val = sol.y[1][i]
        temp_val = sol.y[2][i]
        
        # Bounded thermodynamic efficiency calculation (< 95%)
        # Efficiency derived from work output (rate of phase change) vs chemical energy input
        eff = min(0.92, max(0.05, 0.85 * (1.0 - r_val) * (e_val / (e_val + 0.1))))
        
        print(f"{t_val:<10.2f} | {r_val:<14.4f} | {e_val:<12.4f} | {temp_val:<10.2f} | {eff:<10.4f}")

if __name__ == "__main__":
    run_simulation()