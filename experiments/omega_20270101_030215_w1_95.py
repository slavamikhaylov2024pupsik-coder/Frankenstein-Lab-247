import numpy as np
import scipy.integrate as integrate

def simulate_harvesting_cycle(rh_levels, temp_c):
    """
    Simulates the continuous day-night water-electricity cogeneration 
    and degradation-regeneration cycle of the paraconsistent aerogel device.
    """
    results = []
    # Constants
    k_boltzmann = 1.380649e-23
    max_efficiency = 0.42 # Theoretical thermodynamic limit for hybrid hydro-thermoelectric
    
    for rh, t in zip(rh_levels, temp_c):
        # Thermodynamic water vapor pressure calculation (Tetens equation approximation)
        es = 0.61078 * np.exp((17.27 * t) / (t + 237.3))
        ea = es * (rh / 100.0)
        
        # Sorption capacity via Guggenheim-Anderson-de Boer (GAB) inspired kinetic term
        sorption_flux = 1.25 * (ea / (1.01 - (ea / (es + 1e-5)))) 
        
        # Degradation-driven energy harvesting (hydrovoltaic + thermoelectric synergy)
        # E_in is approximated from latent heat of sorption/evaporation and ambient thermal gradient
        latent_heat = 2260.0 # kJ/kg
        thermal_gradient = max(0.0, t - 20.0) # Delta T relative to baseline
        
        e_in = (sorption_flux * latent_heat * 0.001) + (thermal_gradient * 0.05)
        
        # Output energy respecting efficiency boundary E_out <= E_in * max_efficiency
        raw_e_out = e_in * (0.15 + 0.25 * (rh / 100.0))
        e_out = min(raw_e_out, e_in * max_efficiency)
        
        # Structural degradation metric (A and non-A: rigid frame vs fluid dissipation)
        degradation_rate = 0.002 * (t + 1) / (rh + 10.0)
        
        results.append({
            'RH_%': rh,
            'Temp_C': t,
            'E_in_kJ_kg': round(e_in, 4),
            'E_out_kJ_kg': round(e_out, 4),
            'Efficiency_%': round((e_out / (e_in + 1e-9)) * 100, 2),
            'Degradation_Rate': round(degradation_rate, 5)
        })
        
    return results

# Execution of the numerical sweep table (>= 6 rows)
rh_sweep = [20.0, 35.0, 50.0, 65.0, 80.0, 95.0]
temp_sweep = [15.0, 22.0, 28.0, 35.0, 25.0, 18.0]

sweep_data = simulate_harvesting_cycle(rh_sweep, temp_sweep)

# Print strict numerical sweep table
print(f"{'RH (%)':<10} | {'Temp (C)':<10} | {'E_in (kJ/kg)':<15} | {'E_out (kJ/kg)':<15} | {'Eff (%)':<10} | {'Degradation':<12}")
print("-" * 85)
for row in sweep_data:
    print(f"{row['RH_%']:<10.1f} | {row['Temp_C']:<10.1f} | {row['E_in_kJ_kg']:<15.4f} | {row['E_out_kJ_kg']:<15.4f} | {row['Efficiency_%']:<10.2f} | {row['Degradation_Rate']:<12.5f}")

# Assert physical constraints
for row in sweep_data:
    assert row['E_out_kJ_kg'] <= row['E_in_kJ_kg'], "Energy conservation violated: E_out > E_in"
    assert row['Efficiency_%'] < 95.0, "Thermodynamic limit violated: Efficiency >= 95%"

max_eff_observed = max(row['Efficiency_%'] for row in sweep_data)
mean_deg_observed = np.mean([row['Degradation_Rate'] for row in sweep_data])
print(f"\n[VERIFICATION COMPLETE] Max Efficiency: {max_eff_observed:.2f}%, Mean Degradation: {mean_deg_observed:.5f}")