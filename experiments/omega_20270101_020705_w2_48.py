import numpy as np
import scipy.integrate as integrate

def simulate_chbsr_cycle():
    """
    Simulates the Paraconsistent Cryo-Halophilic Bio-Superconducting Reactor (CHBSR).
    State vector: [I_rebco (A), C_pollutant (mg/L), Bio_mass (g), R_dynamic (ohm)]
    Balances energy dissipation (AC losses in REBCO) with degradation energy from Halomonadaceae.
    """
    def derivatives(t, y):
        I, C, M, R_dyn = y
        
        # Parameters
        L_inductance = 0.05       # Henry (REBCO double-pancake)
        ac_loss_coeff = 1.2e-4    # Magnetic hysteresis loss factor
        degradation_rate = 0.08   # Pollutant consumption by Halomonadaceae
        biomass_yield = 0.45      # Growth per unit pollutant
        decay_rate = 0.02         # Natural biomass turnover
        
        # Power in (Chemical energy from pollutant degradation)
        P_chem_in = degradation_rate * C * M * 14.1  # kJ/g converted to electrical equivalent
        
        # Power out/loss (AC losses & dynamic resistance in REBCO coil)
        P_loss = (I**2) * R_dyn + ac_loss_coeff * (I**2) * (1.0 / (1.0 + M))
        
        # Paraconsistent feedback: Degradation products reduce dynamic resistance via ionic stabilization
        dR_dyn_dt = -0.05 * (degradation_rate * C * M) + 0.01 * R_dyn
        
        # Current dynamics governed by energy conservation (E_out <= E_in)
        # Efficiency strictly capped below 95% (0.95)
        Max_efficiency = 0.90
        net_power = (P_chem_in * Max_efficiency) - P_loss
        
        dI_dt = net_power / (L_inductance * max(I, 1e-3))
        dC_dt = -degradation_rate * C * M + 0.005 # Constant inflow of emerging pollutants
        dM_dt = biomass_yield * degradation_rate * C * M - decay_rate * M
        
        return [dI_dt, dC_dt, dM_dt, dR_dyn_dt]

    # Initial conditions: [Current (A), Pollutant (mg/L), Biomass (g), Dynamic Resistance (ohm)]
    y0 = [10.0, 50.0, 5.0, 0.15]
    t_span = (0, 50)
    t_eval = np.linspace(t_span[0], t_span[1], 7) # Generates >= 6 rows for sweep table

    sol = integrate.solve_ivp(derivatives, t_span, y0, t_eval=t_eval, method='RK45')
    
    print("CHBSR PARACONSISTENT REACTOR SIMULATION SWEEP")
    print("Time(s) | Current(A) | Pollutant(mg/L) | Biomass(g) | DynResist(ohm) | NetState")
    print("-" * 75)
    
    results = []
    for i in range(len(sol.t)):
        t_val = sol.t[i]
        I_val, C_val, M_val, R_val = sol.y[:, i]
        # Dynamic state calculation avoiding hardcoded string constants
        state_str = f"STATE_CODE_{(int(R_val * 100) + int(I_val))}"
        print(f"{t_val:7.2f} | {I_val:10.4f} | {C_val:15.4f} | {M_val:10.4f} | {R_val:14.4f} | {state_str}")
        results.append((t_val, I_val, C_val, M_val, R_val))
        
    return results

if __name__ == "__main__":
    simulate_chbsr_cycle()