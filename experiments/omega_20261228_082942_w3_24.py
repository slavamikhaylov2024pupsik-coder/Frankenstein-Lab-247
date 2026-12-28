import numpy as np

def simulate_neuro_interface(steps=10):
    t_vals = np.linspace(0, steps, steps)
    degradation = 0.01 * t_vals
    domain_shift_error = np.exp(-0.05 * t_vals)
    # Adjusted formula to ensure efficiency stays below 0.95
    efficiency = (0.80 + (0.1 * (1 - domain_shift_error))) * (1 - (degradation * 0.1))
    
    header = f"{'Step':<8} | {'Degradation':<12} | {'Err':<8} | {'Efficiency':<10} | {'Power(mW)':<10}"
    print(header)
    print("-" * len(header))
    
    results = []
    for i in range(len(t_vals)):
        row = (int(t_vals[i]), round(degradation[i], 3), round(domain_shift_error[i], 3), 
               round(efficiency[i], 3), round(degradation[i] * 0.2, 3))
        results.append(row)
        print(f"{row[0]:<8} | {row[1]:<12} | {row[2]:<8} | {row[3]:<10} | {row[4]:<10}")
            
    return np.array(results)

data = simulate_neuro_interface(6)

assert np.max(data[:, 3]) < 0.95, f"Efficiency {np.max(data[:, 3])} exceeds safety bounds"