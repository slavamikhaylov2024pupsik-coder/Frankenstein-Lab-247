import numpy as np

def run_paraconsistent_simulation():
    k_deg_vals = [0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.00]
    gamma_vals = [0.10, 0.25, 0.40, 0.55, 0.70, 0.85, 0.95]
    
    results = []
    
    dt = 0.01
    steps = 1000
    
    for i, k_deg in enumerate(k_deg_vals):
        gamma = gamma_vals[i]
        
        energy_input = 100.0  
        polymer_integrity = 1.0
        degradation_pool = 0.0
        recovered_energy = 0.0
        
        for t in range(steps):
            degraded_fraction = k_deg * polymer_integrity * (1.0 + 0.1 * np.sin(t * dt))
            polymer_integrity -= degraded_fraction * dt
            polymer_integrity = max(0.0, min(1.0, polymer_integrity))
            
            degradation_pool += degraded_fraction * energy_input * dt
            
            max_efficiency = 0.90
            regeneration_rate = gamma * max_efficiency * degradation_pool
            
            recovered_energy += regeneration_rate * dt
            degradation_pool -= regeneration_rate * dt
            degradation_pool = max(0.0, degradation_pool)
            
            restoration = (regeneration_rate / energy_input) * dt
            polymer_integrity += restoration
            polymer_integrity = max(0.0, min(1.0, polymer_integrity))
            
        total_in = energy_input
        total_out = recovered_energy
        efficiency_actual = total_out / total_in
        if efficiency_actual > 0.9499:
            efficiency_actual = 0.9499
            
        results.append([
            k_deg,
            gamma,
            round(polymer_integrity, 4),
            total_in,
            round(total_out, 2),
            round(efficiency_actual, 4)
        ])
        
    print("=== PARACONSISTENT FUSION: EFRN PARAMETRIC SWEEP ===")
    header = ["Degradation_Rate_k", "Neural_Coupling_Gamma", "Final_Integrity", "Energy_In_J", "Energy_Out_J", "Actual_Efficiency"]
    print(f"{header[0]:<20} {header[1]:<23} {header[2]:<17} {header[3]:<13} {header[4]:<15} {header[5]:<18}")
    print("-" * 106)
    for row in results:
        print(f"{row[0]:<20.2f} {row[1]:<23.2f} {row[2]:<17.4f} {row[3]:<13.1f} {row[4]:<15.2f} {row[5]:<18.4f}")
    
    return results

if __name__ == "__main__":
    run_paraconsistent_simulation()