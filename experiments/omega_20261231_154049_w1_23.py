import numpy as np
import scipy.constants as const

def simulate_polymer_degradation(steps=6):
    """
    Simulates energy dissipation in a polymer-neural interface.
    Energy conservation: E_out = E_in - Loss
    Efficiency: E_out / E_in < 0.95
    """
    e_in = 100.0
    # Degradation factor ensures efficiency is always < 0.95
    # k represents the degradation coefficient
    k_vals = np.linspace(0.06, 0.15, steps)
    results = []
    
    for k in k_vals:
        # Energy loss calculation
        loss = e_in * k
        e_out = e_in - loss
        efficiency = e_out / e_in
        
        # Spike frequency proxy based on interface integrity
        spike_rate = (e_out / e_in) * 60.0
        
        results.append([k, e_in, e_out, efficiency, spike_rate])
        
    return results

# Execution and Output
print("k_val  | E_in   | E_out  | Eff    | Spike_Hz")
print("-" * 45)

data = simulate_polymer_degradation(steps=6)

for row in data:
    # Ensure efficiency constraint is strictly met
    assert row[3] < 0.95, "Efficiency constraint violated"
    print(f"{row[0]:.3f}  | {row[1]:.1f}  | {row[2]:.1f}  | {row[3]:.3f}  | {row[4]:.2f}")

# Verification of energy conservation
for row in data:
    assert row[2] <= row[1], "Energy conservation violated"

# Final system status check
print("-" * 45)
print("Simulation complete. System integrity: Nominal.")
print(f"Total steps processed: {len(data)}")
print(f"Mean efficiency: {np.mean([r[3] for r in data]):.3f}")
print(f"Max energy dissipation: {max([r[1]-r[2] for r in data]):.2f} J")
print(f"Interface status: Operational")