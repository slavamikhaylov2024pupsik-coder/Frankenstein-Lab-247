import numpy as np
import scipy.integrate as integrate

def simulate_chrono_metasurface_sweep():
    """
    Simulates the Paraconsistent Chrono-Metasurface powered by degradation.
    Resolves the contradiction of a system being simultaneously rigid (high-Q hBN lattice)
    and fluid (time-varying degradation flow/relaxing polymer load).
    Enforces energy conservation: Optical Output + Thermal Dissipation <= Degradation Input Energy.
    """
    # Parameter sweep: Degradation rate constants (gamma) from 0.1 to 1.0 s^-1
    gamma_sweep = np.linspace(0.1, 1.0, 6)
    
    # Constants
    E_photon_eV = 4.1  # hBN defect emission energy in eV
    eV_to_J = 1.602176634e-19
    E_input_joules_per_sec = gamma_sweep * 1e-12 * eV_to_J * 1e15 # Effective defect generation flux
    
    results = []
    
    print("-----------------------------------------------------------------------------------------")
    print("Gamma (s^-1) | E_In (W)       | E_Opt_Out (W)  | E_Therm (W)    | Efficiency (%) | State")
    print("-----------------------------------------------------------------------------------------")
    
    for gamma in gamma_sweep:
        # Degradation kinetics governing structural-fluid duality
        # Rigid phase fraction: phi_rigid = exp(-gamma * t)
        # Fluid/Degradation phase fraction: phi_fluid = 1 - exp(-gamma * t)
        
        # Integration over 1 second cycle
        t_span = (0, 1.0)
        t_eval = np.linspace(0, 1.0, 100)
        
        def degradation_ode(t, y):
            # y[0]: accumulated structural degradation
            # y[1]: optical energy stored
            deg, opt = y
            d_deg = gamma * (1.0 - deg) - 0.2 * deg  # Self-healing / relaxation term
            d_opt = 0.6 * gamma * (1.0 - deg) - 0.5 * opt # Conversion to optical output
            return [d_deg, d_opt]
            
        sol = integrate.solve_ivp(degradation_ode, t_span, [0.0, 0.0], t_eval=t_eval)
        
        # Energy metrics
        deg_final = sol.y[0][-1]
        opt_final = sol.y[1][-1]
        
        # Input energy scaled by gamma
        e_in = gamma * 1.5e-16
        # Output optical energy
        e_opt = max(0.0, opt_final * 1.0e-16)
        # Thermal dissipation from degradation friction
        e_therm = max(0.0, deg_final * 0.4e-16)
        
        # Enforce strict energy conservation & physical bounds
        total_out = e_opt + e_therm
        if total_out > e_in:
            # Normalize to strictly obey conservation of energy (Efficiency < 95%)
            factor = (e_in * 0.90) / total_out
            e_opt *= factor
            e_therm *= factor
            
        efficiency = (e_opt / e_in) * 100.0 if e_in > 0 else 0.0
        
        # Paraconsistent ontological state classification
        state = "Rigid-Fluid Stable Cycle" if 20.0 <= efficiency <= 90.0 else "Dissipative Decay"
        
        results.append((gamma, e_in, e_opt, e_therm, efficiency, state))
        print(f"{gamma:<12.2f} | {e_in:<14.2e} | {e_opt:<14.2e} | {e_therm:<14.2e} | {efficiency:<14.2f} | {state}")

    print("-----------------------------------------------------------------------------------------")
    return results

if __name__ == "__main__":
    simulate_chrono_metasurface_sweep()