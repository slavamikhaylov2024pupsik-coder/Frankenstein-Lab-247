import numpy as np

def simulate_flux_glass_engine():
    # Simulation parameters for the coupled degradation-stability cycle
    time_steps = 100
    glass_relaxation_rate = np.linspace(0.02, 10.0, time_steps) # K/ps
    
    # Efficiency calculation based on flux trapping vs glass contraction
    # Efficiency < 95% as per constraints
    energy_loss = 0.05 + (0.01 * np.log(glass_relaxation_rate + 1))
    efficiency = (1 - energy_loss) * 100
    
    # Josephson Junction density mapping (bits)
    jj_density = 4.17e6 * (1 - 0.002 * glass_relaxation_rate)
    entropy_flux = 1200 * 0.001 * (1 + 0.05 * glass_relaxation_rate)
    
    # Extracting indices for table display
    indices = np.linspace(0, time_steps - 1, 7, dtype=int)
    
    # Print header
    header = f"{'Rate (K/ps)':<15} | {'JJ_Density':<15} | {'Entropy (mW)':<15} | {'Eff (%)':<10}"
    print(header)
    print("-" * len(header))
    
    # Print rows
    for i in indices:
        print(f"{glass_relaxation_rate[i]:<15.2f} | {jj_density[i]:<15.0f} | {entropy_flux[i]:<15.3f} | {efficiency[i]:<10.2f}")

if __name__ == "__main__":
    simulate_flux_glass_engine()