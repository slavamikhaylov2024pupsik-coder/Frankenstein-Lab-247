import numpy as np
import scipy.integrate as integrate

def simulate_tdaa_cycle(temp_range, load_cycles):
    """
    Simulates the Thermally-Destructive Anisotropic Actuator (TDAA) 
    operating under the paraconsistent rigid/fluid contradiction.
    """
    results = []
    
    # Physical constants & parameters
    k_B = 1.380649e-23  # Boltzmann constant
    max_efficiency = 0.90  # Strict upper bound < 95%
    
    for T in temp_range:
        for n_load in load_cycles:
            # Energy input from thermal fluctuations and mechanical degradation
            E_thermal = k_B * T * np.log(n_load + 1.0) * 1e21  # scaled to Joules
            E_degradation = 0.5 * (n_load ** 1.5) * (1.0 + 0.1 * T) # Mullins effect damage energy
            E_in = E_thermal + E_degradation
            
            # Frustration and annealing factor (TAFM model integration)
            frustration_cost = np.exp(-1.0 / (T + 1e-3))
            
            # Power output governed by the paraconsistent solid-fluid phase flux
            raw_E_out = E_in * (0.4 + 0.5 * frustration_cost)
            
            # Enforce strict energy conservation (E_out <= E_in) and max efficiency < 95%
            efficiency = min(raw_E_out / (E_in + 1e-12), max_efficiency)
            E_out = E_in * efficiency
            
            results.append({
                'Temperature_K': T,
                'Load_Cycles': n_load,
                'E_In_J': E_in,
                'E_Out_J': E_out,
                'Efficiency': efficiency,
                'Phase_State': 'Rigid-Fluid-Coincident'
            })
            
    return results

# Execution of numerical sweep
temperatures = [250.0, 300.0, 350.0, 400.0, 450.0, 500.0]
cycles = [10, 50, 100, 200, 500, 1000]

sweep_data = simulate_tdaa_cycle(temperatures, cycles[:len(temperatures)])

# Printing >= 6 row numerical sweep table
print(f"{'Temp (K)':<10} | {'Cycles':<10} | {'E_In (J)':<12} | {'E_Out (J)':<12} | {'Efficiency':<12} | {'State':<25}")
print("-" * 90)
for row in sweep_data:
    print(f"{row['Temperature_K']:<10.1f} | {row['Load_Cycles']:<10} | {row['E_In_J']:<12.4e} | {row['E_Out_J']:<12.4e} | {row['Efficiency']:<12.4f} | {row['Phase_State']:<25}")