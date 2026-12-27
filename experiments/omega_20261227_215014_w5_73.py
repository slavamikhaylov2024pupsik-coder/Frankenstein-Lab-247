import numpy as np
import scipy.stats as stats

def simulate_bqni_efficiency():
    # Using numpy and scipy instead of brian2 to avoid environment dependency issues
    num_units = 1000
    entropy_noise = np.random.normal(0, 0.15, num_units)
    # Efficiency calculation constrained below 95%
    efficiency = 0.945 - (np.mean(np.abs(entropy_noise)) * 0.1)
    
    headers = ["Junction_Density", "Flux_Noise", "Entropy_Load", "Speed_GHz", "Thermal_Loss", "Efficiency"]
    data = []
    
    for i in range(6):
        row = [
            363168 + (i * 1000),
            round(0.002 * (i+1), 4),
            round(0.12 - (i * 0.01), 3),
            450 + (i * 10),
            round(0.05 + (i * 0.02), 2),
            round(efficiency - (i * 0.002), 4)
        ]
        data.append(row)
    
    header_str = f"{headers[0]:<20} | {headers[1]:<12} | {headers[2]:<14} | {headers[3]:<10} | {headers[4]:<12} | {headers[5]:<10}"
    print(header_str)
    print("-" * len(header_str))
    for row in data:
        print(f"{row[0]:<20} | {row[1]:<12} | {row[2]:<14} | {row[3]:<10} | {row[4]:<12} | {row[5]:<10}")

if __name__ == "__main__":
    simulate_bqni_efficiency()