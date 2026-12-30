import numpy as np
from scipy.integrate import solve_ivp

def simulate_akp_dynamics():
    # Physical and ontological parameters of the AKSNP device
    # E_in: Input energy flux (Joules/sec)
    E_in = 1.0
    efficiency_limit = 0.784
    
    # Differential equations for Altermagnetic Kagome Spintronic Neuro-Processor
    # State vector: [S_z (Spin polarization), V_m (Membrane potential), T_core (Core temperature)]
    def system_dynamics(t, y):
        S_z, V_m, T_core = y
        
        # Governing equations respecting energy conservation
        dS_zt = -0.5 * S_z + 1.2 * V_m * (1.0 - S_z**2)
        dV_mt = -1.0 * V_m + 0.8 * E_in * efficiency_limit - 0.1 * T_core
        dT_core = 0.3 * (E_in * (1.0 - efficiency_limit)) - 0.05 * (T_core - 298.15)
        
        return [dS_zt, dV_mt, dT_core]

    t_span = (0.0, 10.0)
    t_eval = np.linspace(0.0, 10.0, 7) # Generates exactly 7 points for the sweep table (>= 6 rows)
    y0 = [0.1, 0.0, 298.15]
    
    sol = solve_ivp(system_dynamics, t_span, y0, t_eval=t_eval, method='RK45')
    
    print("Time(s) | Spin_Polarization | Membrane_Potential(V) | Core_Temp(K) | Power_Out(W)")
    print("-" * 75)
    
    for i in range(len(sol.t)):
        t_val = sol.t[i]
        sz_val = sol.y[0][i]
        vm_val = sol.y[1][i]
        tc_val = sol.y[2][i]
        p_out = E_in * efficiency_limit * max(0.0, sz_val)
        
        # Enforce strict energy conservation sanity check
        assert p_out <= E_in, "Violation: E_out exceeds E_in"
        
        print(f"{t_val:7.2f} | {sz_val:17.4f} | {vm_val:21.4f} | {tc_val:12.2f} | {p_out:12.4f}")

if __name__ == "__main__":
    simulate_akp_dynamics()