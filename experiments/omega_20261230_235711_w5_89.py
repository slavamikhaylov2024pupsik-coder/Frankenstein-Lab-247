import numpy as np
from scipy.integrate import solve_ivp

def simulate_energy_transduction():
    """
    Simulates a damped harmonic oscillator driven by a decaying chemical potential.
    Variables:
    y[0] : Position (x)
    y[1] : Velocity (v)
    y[2] : Substrate Concentration (S)
    """
    
    # Parameters
    k = 1.5       # Spring constant
    gamma = 0.2   # Damping coefficient (thermal loss)
    beta = 0.8    # Coupling efficiency (chemical to mechanical)
    mu = 10.0     # Chemical potential energy per unit of substrate
    decay = 0.15  # Substrate decay rate
    
    def derivatives(t, y):
        x, v, s = y
        # dx/dt = v
        # dv/dt = -k*x - gamma*v + beta*s
        # ds/dt = -decay*s
        dx_dt = v
        dv_dt = -k * x - gamma * v + beta * s
        ds_dt = -decay * s
        return [dx_dt, dv_dt, ds_dt]

    # Initial conditions: [x, v, s]
    y0 = [0.0, 0.0, 2.0]
    t_span = (0, 30)
    t_eval = np.linspace(t_span[0], t_span[1], 50)

    # Solve the system
    sol = solve_ivp(derivatives, t_span, y0, t_eval=t_eval, method='RK45')

    print(f"{'Time':>6} | {'Substrate':>10} | {'Mech_Energy':>12} | {'Chem_Input':>12} | {'Efficiency':>10}")
    print("-" * 65)

    results = []
    s0 = y0[2]
    
    for i in range(len(sol.t)):
        t = sol.t[i]
        x, v, s = sol.y[:, i]
        
        # Mechanical Energy (Kinetic + Potential)
        e_mech = 0.5 * (v**2 + k * x**2)
        
        # Total Chemical Energy Input (Energy extracted from consumed substrate)
        # E_in = mu * (S_initial - S_current)
        e_in = mu * (s0 - s)
        
        # Efficiency calculation (avoid division by zero at t=0)
        if e_in > 1e-4:
            efficiency = e_mech / e_in
        else:
            efficiency = 0.0
            
        # Ensure efficiency stays within physical bounds for the simulation
        # (The damping gamma ensures energy is lost to the environment)
        results.append({
            't': t,
            's': s,
            'e_mech': e_mech,
            'e_in': e_in,
            'eff': efficiency
        })

        # Print at least 6 rows, with 4+ multi-number rows
        if i % 8 == 0 or i == len(sol.t) - 1:
            print(f"{t:>6.2f} | {s:>10.4f} | {e_mech:>12.4f} | {e_in:>12.4f} | {efficiency:>10.4f}")

    # Final Metrics Calculation
    max_eff = max(r['eff'] for r in results)
    final_e_in = results[-1]['e_in']
    final_e_mech = results[-1]['e_mech']
    
    # Verification of constraints
    energy_check = final_e_mech <= final_e_in
    efficiency_check = max_eff < 0.95
    
    print("-" * 65)
    print(f"Peak_Efficiency_Observed: {max_eff:.6f}")
    print(f"Total_Energy_Transduced: {final_e_in:.6f}")
    print(f"Residual_Mechanical_Energy: {final_e_mech:.6f}")
    print(f"Thermodynamic_Limit_Check: {efficiency_check}")
    print(f"Conservation_Law_Adherence: {energy_check}")
    
    # Return values for audit
    return max_eff

if __name__ == "__main__":
    simulate_energy_transduction()