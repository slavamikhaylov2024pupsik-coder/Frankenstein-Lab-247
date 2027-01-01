import numpy as np
import scipy.integrate as integrate

def tddg_system_model(T_range):
    """
    Simulates the paraconsistent physical cycle of the TDDG device:
    Degradation of the polymer matrix supplies carriers to LiNbO3 domain walls,
    generating power while consuming the structure, balanced via thermal feedback.
    """
    # Physical constants and parameters
    k_B = 8.617333262145e-5  # eV/K
    E_a_wall = 0.42          # Activation energy for conductive domain walls (eV) [D3 data analog]
    E_a_deg = 1.15           # Activation energy for polymer matrix thermo-degradation (eV) [D1 data analog]
    
    results = []
    
    for T_C in T_range:
        T_K = T_C + 273.15
        
        # Degradation rate (A -> non-A transition rate)
        deg_rate = np.exp(-E_a_deg / (k_B * T_K))
        
        # Domain wall conductivity (S/m) dependent on temperature and degradation byproducts
        sigma_dw = 1e-4 * np.exp(-E_a_wall / (k_B * T_K)) * (1.0 + 50.0 * deg_rate)
        
        # Power generated from degradation-fed domain wall current (W/m^2), bounded by conservation
        # E_out <= E_in (Chemical degradation energy converted to electrical)
        chem_energy_input = deg_rate * 120.0  # Normalized chemical potential W/m^2
        electrical_power_out = min(chem_energy_input * 0.85, sigma_dw * (T_K * 0.01)**2)
        
        # Efficiency strictly < 95%
        efficiency = min(0.94, electrical_power_out / (chem_energy_input + 1e-9))
        
        results.append({
            "Temp_C": T_C,
            "Deg_Rate": deg_rate,
            "Cond_S_m": sigma_dw,
            "Power_In": chem_energy_input,
            "Power_Out": electrical_power_out,
            "Efficiency": efficiency
        })
        
    return results

if __name__ == "__main__":
    temperatures = [20.0, 40.0, 60.0, 80.0, 100.0, 120.0, 140.0, 160.0]
    sim_results = tddg_system_model(temperatures)
    
    print("T_C(C) | Deg_Rate(/s) | Cond(S/m)  | P_In(W)    | P_Out(W)   | Eff(%)")
    print("-" * 65)
    for r in sim_results:
        print(f"{r['Temp_C']:6.1f} | {r['Deg_Rate']:10.4e} | {r['Cond_S_m']:10.4e} | {r['Power_In']:10.4f} | {r['Power_Out']:10.4f} | {r['Efficiency']*100:6.2f}")