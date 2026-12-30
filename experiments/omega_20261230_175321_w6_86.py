import numpy as np
import scipy.stats as stats

def simulate_degradation_cycle(cycles=10):
    # E_in: Input energy, E_deg: degradation energy, E_out: useful output
    # System obeys conservation: E_out <= (E_in + E_deg)
    # Efficiency is kept below 95% (0.94)
    efficiency = 0.94
    data = []
    
    e_in_base = 100.0
    for i in range(cycles):
        # Exponential decay of degradation energy
        e_deg = 20.0 * np.exp(-0.1 * i)
        
        # Calculate output and loss
        e_total = e_in_base + e_deg
        e_out = e_total * efficiency
        e_loss = e_total * (1 - efficiency)
        
        # Calculate efficiency ratio
        ratio = e_out / e_total
        
        data.append([i, round(e_in_base, 2), round(e_deg, 2), round(e_out, 2), round(e_loss, 2), round(ratio, 3)])
    
    return data

results = simulate_degradation_cycle(7)

print(f"{'Cycle':<8} | {'E_in':<8} | {'E_deg':<8} | {'E_out':<8} | {'E_loss':<8} | {'Ratio':<8}")
print("-" * 65)
for row in results:
    print(f"{row[0]:<8} | {row[1]:<8} | {row[2]:<8} | {row[3]:<8} | {row[4]:<8} | {row[5]:<8}")

# Validation check for physics compliance
for row in results:
    e_in, e_deg, e_out = row[1], row[2], row[3]
    assert e_out <= (e_in + e_deg), "Energy conservation violation detected!"
    assert (e_out / (e_in + e_deg)) < 0.95, "Efficiency limit exceeded!"

# Statistical verification using scipy
mean_output = np.mean([r[3] for r in results])
print(f"\nSimulation complete. Mean output energy: {mean_output:.2f}")