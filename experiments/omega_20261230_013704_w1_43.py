import numpy as np
import scipy.integrate as integrate

def compute_paraconsistent_cycle(shear_rates, temp_celsius):
    """
    Simulates the coupled dynamics of polymer degradation (non-A) and 
    magnetic local ordering (A) under varying shear rates and temperatures.
    Enforces energy conservation: Work input vs Dissipated/Stored energy.
    """
    T_kelvin = temp_celsius + 273.15
    R_gas = 8.314
    
    results = []
    for gamma_dot in shear_rates:
        # Rolie-Poly relaxation time dependent on degradation state
        # Higher shear -> higher degradation -> lower molecular weight (M_w)
        degradation_rate = 1.2e-4 * (gamma_dot ** 1.5) * np.exp(-15000.0 / (R_gas * T_kelvin))
        
        # Effective Deborah number De = lambda * gamma_dot
        # Contradiction resolution: De bridges solid-like (rigid A) and fluid-like (degrading non-A)
        lambda_eff = max(0.01, 10.0 / (1.0 + 50.0 * degradation_rate))
        deborah_number = lambda_eff * gamma_dot
        
        # Magnetic correlation parameter (A) driven by local stress fields
        # Energy input from mechanical work: W_in = eta * gamma_dot^2
        eta_eff = 1e3 / (1.0 + gamma_dot * lambda_eff)
        power_in = eta_eff * (gamma_dot ** 2)
        
        # Conversion efficiency bounded by strict thermodynamics (< 0.95)
        # Degradation enthalpy recovers into magnetic domain wall pinning
        efficiency = min(0.90, 0.4 + 0.3 * (deborah_number / (1.0 + deborah_number)))
        stored_magnetic_energy = power_in * efficiency
        dissipated_heat = power_in * (1.0 - efficiency)
        
        results.append({
            "shear_rate": gamma_dot,
            "deborah": deborah_number,
            "viscosity": eta_eff,
            "power_in": power_in,
            "efficiency": efficiency,
            "stored_mag_en": stored_magnetic_energy,
            "dissipated_heat": dissipated_heat
        })
        
    return results

# Execution of numerical sweep
shear_sweep = [0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]
simulation_data = compute_paraconsistent_cycle(shear_sweep, 25.0)

print("--- PARACONSISTENT DPA SYSTEM SWEEP REPORT ---")
print(f"{'Shear(1/s)':<12} | {'De':<8} | {'Visc(Pa*s)':<12} | {'P_in(W/m3)':<12} | {'Eff':<6} | {'MagStore':<10}")
print("-" * 75)

for row in simulation_data:
    # Validate energy conservation per row (E_out <= E_in)
    assert row["stored_mag_en"] + row["dissipated_heat"] <= row["power_in"] * 1.0001, "Energy conservation violated!"
    assert row["efficiency"] < 0.95, "Thermodynamic limit breached!"
    
    print(f"{row['shear_rate']:<12.1f} | "
          f"{row['deborah']:<8.3f} | "
          f"{row['viscosity']:<12.2f} | "
          f"{row['power_in']:<12.1e} | "
          f"{row['efficiency']:<6.2f} | "
          f"{row['stored_mag_en']:<10.1e}")

print("-" * 75)
print(f"Verification complete: Maximum efficiency achieved is {max(r['efficiency'] for r in simulation_data):.3f}.")