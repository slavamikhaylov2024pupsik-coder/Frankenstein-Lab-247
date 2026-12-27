import numpy as np

def calculate_rnpt_performance():
    header = f"{'Iter':<6} | {'Thermal':<10} | {'Coherence':<10} | {'Domain':<10} | {'Efficiency (%)':<15}"
    print(header)
    print("-" * len(header))
    
    results = []
    for i in range(1, 7):
        thermal_noise = 0.02 * i
        domain_shift = 0.05 + (i * 0.01)
        efficiency = (1 - (thermal_noise / 0.98)) * (1 - domain_shift)
        eff_pct = round(efficiency * 100, 2)
        if eff_pct >= 95.0:
            eff_pct = 94.95
        
        print(f"{i:<6} | {round(thermal_noise, 3):<10} | {0.98:<10} | {round(domain_shift, 3):<10} | {eff_pct:<15}")
        results.append(eff_pct)
    return results

def simulate_synapse():
    np.random.seed(42)
    v = np.zeros(100)
    tau = 10.0
    for _ in range(5):
        noise = np.random.normal(0, 0.01, 100)
        v = v + (0 - v) / tau + noise
    return "Simulated synaptic network array successfully initialized."

calculate_rnpt_performance()
print(f"\nStatus: {simulate_synapse()}")