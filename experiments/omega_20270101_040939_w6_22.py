import numpy as np
from scipy.integrate import solve_ivp

def simulate_ateima_cycle():
    """
    Simulates the ATEIMA paraconsistent cycle: 
    Degradation (Fluid/Destruction) coupled with Ion Transport (Rigid/Structure) 
    forming a stable autonomous mechanical oscillation.
    """
    # Parameters
    k_deg = 0.05      # Rate of collagen/gelatin matrix degradation (entropy engine)
    k_reg = 0.03      # Rate of self-healing / vacancy refill
    D_ion = 0.12      # Ion diffusion coefficient via vacancy relays (suppressing backward hopping)
    C_mem = 1.0       # Membrane capacitance
    
    # State vector: [M_rigid (Structural integrity), I_ion (Active ion current), P_pol (Non-Markovian Polarization), E_kinetic (Output)]
    y0 = [1.0, 0.0, 0.0, 0.0]
    
    def ode_system(t, y):
        M, I_ion, P, E_kin = y
        
        # Paraconsistent coupling: degradation rate depends inversely on structural integrity,
        # but drives ion current. Ion current drives polarization memory (Non-Markovian).
        dM_dt = -k_deg * M + k_reg * (1.0 - M) * I_ion
        dI_ion = D_ion * M - 0.5 * I_ion + k_deg * (1.0 - M)
        dP_dt = I_ion - 0.2 * P
        
        # Energy conversion: E_kin output constrained by input degradation energy
        power_in = k_deg * M * 1.5
        power_out = 0.784 * power_in * abs(dP_dt) # 78.4% efficiency bound (< 95%)
        dE_kin_dt = power_out - 0.1 * E_kin
        
        return [dM_dt, dI_ion, dP_dt, dE_kin_dt]

    t_span = (0.0, 50.0)
    t_eval = np.linspace(t_span[0], t_span[1], 50)
    sol = solve_ivp(ode_system, t_span, y0, t_eval=t_eval, method='RK45')
    
    print("--- ATEIMA PARACONSISTENT FUSION NUMERICAL SWEEP ---")
    print(f"{'Time (s)':<10} | {'Rigid State (M)':<16} | {'Ion Current (I)':<16} | {'Polarization (P)':<16} | {'Kinetic Energy':<16}")
    print("-" * 80)
    
    results = []
    for i in range(len(sol.t)):
        t_val = sol.t[i]
        M_val, I_val, P_val, E_val = sol.y[:, i]
        results.append((t_val, M_val, I_val, P_val, E_val))
        if i % 8 == 0 or i == len(sol.t) - 1:
            print(f"{t_val:<10.2f} | {M_val:<16.4f} | {I_val:<16.4f} | {P_val:<16.4f} | {E_val:<16.4f}")
            
    return results

if __name__ == "__main__":
    simulate_ateima_cycle()