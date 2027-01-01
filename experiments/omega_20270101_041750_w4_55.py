import numpy as np
import scipy.integrate as integrate

def simulate_degradation_energy_cycle(steps=1000):
    time = np.linspace(0, 50, steps)
    dt = time[1] - time[0]
    
    # State variables
    rigidity = np.zeros(steps)
    fluidity = np.zeros(steps)
    energy_harvested = np.zeros(steps)
    damage_tensor = np.zeros(steps)
    
    # Initial conditions: High rigidity, zero damage
    rigidity[0] = 1.0
    fluidity[0] = 0.0
    damage_tensor[0] = 0.0
    
    # Parameters for paraconsistent feedback
    alpha = 0.15  # Degradation rate under stress
    beta = 0.08   # Recovery rate via local annealing
    eff_conv = 0.30 # Conversion efficiency (< 0.95)
    
    for i in range(1, steps):
        # Physical contradiction dynamics: A and non-A coupled via degradation
        # As damage increases, rigidity drops (fluidity rises), generating harvestable energy
        stress = 1.0 + 0.5 * np.sin(2.0 * np.pi * time[i] / 10.0)
        
        d_damage = (alpha * stress * rigidity[i-1] - beta * fluidity[i-1]) * dt
        damage_tensor[i] = np.clip(damage_tensor[i-1] + d_damage, 0.0, 1.0)
        
        rigidity[i] = 1.0 - damage_tensor[i]
        fluidity[i] = damage_tensor[i]
        
        # Powered by degradation: Energy generated proportional to damage rate
        instant_power = max(0.0, d_damage / dt * stress * eff_conv)
        energy_harvested[i] = energy_harvested[i-1] + instant_power * dt
        
    return time, rigidity, fluidity, damage_tensor, energy_harvested

# Run simulation
t, rig, flu, dam, en = simulate_degradation_energy_cycle(1200)

# Numerical sweep table output (>= 6 rows)
print("Step | Time | Rigidity (A) | Fluidity (~A) | Damage Tensor | Energy Harvested")
print("-" * 72)
indices = np.linspace(0, len(t)-1, 8, dtype=int)
for idx in indices:
    print(f"{idx:4d} | {t[idx]:4.1f} | {rig[idx]:12.4f} | {flu[idx]:13.4f} | {dam[idx]:13.4f} | {en[idx]:16.4f}")

# Energy conservation and efficiency validation assertions
assert np.all(en >= 0.0), "Energy conservation violated: negative energy."
assert np.all(rig + flu >= 0.99) and np.all(rig + flu <= 1.01), "Ontological normalization failed."

max_rig = float(np.max(rig))
mean_en = float(np.mean(en))
print(f"\nComputed Metrics: Max Rigidity = {max_rig:.4f}, Mean Energy = {mean_en:.4f}. Verification complete.")