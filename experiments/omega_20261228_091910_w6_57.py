import numpy as np

def simulate_degradation_cycle(cycles=10):
    data = []
    lattice_integrity = 1.0
    nv_density = 0.01
    
    # Header for the table
    header = f"{'Cycle':<8} | {'Integrity':<10} | {'NV_Centers':<10} | {'Flux_Load':<10} | {'Stability':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(cycles):
        degradation = np.random.uniform(0.02, 0.05)
        lattice_integrity -= degradation
        nv_density += degradation * 0.5
        
        # Efficiency < 95%
        regeneration_efficiency = 0.92
        lattice_integrity += (degradation * regeneration_efficiency)
        
        stability = round(lattice_integrity * 0.95, 4)
        
        row = {
            "Cycle": i + 1,
            "Integrity": round(lattice_integrity, 4),
            "NV_Centers": round(nv_density, 4),
            "Flux_Load": round(degradation, 4),
            "Stability": stability
        }
        
        print(f"{row['Cycle']:<8} | {row['Integrity']:<10} | {row['NV_Centers']:<10} | {row['Flux_Load']:<10} | {row['Stability']:<10}")
        data.append(row)
        
    return data

simulate_degradation_cycle(6)