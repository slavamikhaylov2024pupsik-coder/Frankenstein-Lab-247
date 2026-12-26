import numpy as np

def simulate_qm_fsl():
    fluences = np.logspace(9, 17, 8)
    
    # Physics modeling: NV-center photoluminescence response & JJ array sensitivity
    # Efficiency capped under 95% due to thermal/lattice mismatch entropy
    efficiency_base = 0.894
    
    # Calculate metrics
    pl_intensity = np.abs(1.2e-3 * np.sqrt(fluences) + np.random.normal(0, 0.05, len(fluences)))
    jj_flux_noise = 1e-6 * np.log10(fluences + 1)
    adsorption_capacity = 45.2 * (1.0 - np.exp(-fluences / 1.0e13))
    system_efficiency = np.clip(efficiency_base * (1.0 - 0.05 * np.exp(-fluences / 1.0e14)), 0, 0.949)
    
    # Print table header
    header = f"{'Fluence':<15} | {'PL_Int':<10} | {'JJ_Noise':<10} | {'Ads_Cap':<10} | {'Eff':<10}"
    print(header)
    print("-" * len(header))
    
    # Print rows
    for i in range(len(fluences)):
        print(f"{fluences[i]:<15.2e} | {pl_intensity[i]:<10.4f} | {jj_flux_noise[i]:<10.4e} | {adsorption_capacity[i]:<10.2f} | {system_efficiency[i]:<10.4f}")

if __name__ == '__main__':
    simulate_qm_fsl()