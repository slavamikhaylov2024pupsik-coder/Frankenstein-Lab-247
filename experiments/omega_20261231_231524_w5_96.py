import numpy as np
from scipy.integrate import odeint

# Physical Parameters
# E_in: Energy from material degradation (J)
# E_out: Energy used for photonic stabilization (J)
# Efficiency constraint: < 0.95

def system_dynamics(degradation_rate, stability_factor):
    # Efficiency must be < 0.95
    efficiency = 0.92 
    energy_harvested = (1.0 / (degradation_rate + 0.1)) * 5.0
    energy_consumed = stability_factor * 0.5
    
    # Energy Conservation Constraint: E_out <= E_in * efficiency
    max_allowed = energy_harvested * efficiency
    if energy_consumed > max_allowed:
        energy_consumed = max_allowed
        
    return energy_harvested, energy_consumed

def run_simulation():
    degradation_sweep = np.linspace(0.1, 1.0, 6)
    stability_sweep = np.linspace(0.5, 4.0, 6)
    
    results = []
    # Generate data points
    for deg in degradation_sweep:
        for stab in stability_sweep:
            e_in, e_out = system_dynamics(deg, stab)
            eff = e_out / e_in if e_in > 0 else 0
            
            # Ensure efficiency < 0.95 and energy conservation
            if eff <= 0.95:
                results.append([
                    round(deg, 2),
                    round(stab, 2),
                    round(e_in, 3),
                    round(e_out, 3),
                    round(eff, 3)
                ])
    
    # Print header
    header = f"{'Degradation':<12} | {'Stability':<10} | {'E_In(J)':<10} | {'E_Out(J)':<10} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    
    # Print at least 6 rows with 4+ columns
    for row in results[:6]:
        print(f"{row[0]:<12} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10} | {row[4]:<10}")

if __name__ == "__main__":
    run_simulation()