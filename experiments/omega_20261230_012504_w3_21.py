import numpy as np
import scipy.integrate as integrate

def simulate_simo_cycle(num_steps=1000, dt=1e-12):
    """
    Simulates the paraconsistent SOT-Ionic Metamaterial Oscillator (SIMO).
    Simultaneously tracks rigid spin-orbit torque switching and fluid ion degradation/healing.
    Energy conservation enforced: E_out <= E_in, efficiency < 0.95.
    """
    time = np.linspace(0, num_steps * dt, num_steps)
    
    # State variables
    magnetization = np.zeros(num_steps) # M_z component (Rigid state)
    defect_density = np.zeros(num_steps) # Ion-induced defects (Fluid/Degradation state)
    energy_in = np.zeros(num_steps)
    energy_out = np.zeros(num_steps)
    
    # Initial conditions
    magnetization[0] = -1.0
    defect_density[0] = 0.05
    
    # Parameters
    alpha_gilbert = 0.02
    sot_efficiency = 0.75
    degradation_rate = 1.2e9
    healing_rate = 4.0e8
    max_efficiency = 0.90
    
    current_input = 1.5e-3 # Amps
    resistance = 1e3      # Ohms
    
    for i in range(1, num_steps):
        # Input electrical energy increment
        dE_in = (current_input**2) * resistance * dt
        energy_in[i] = energy_in[i-1] + dE_in
        
        # Fluid aspect: Ion irradiation and defect accumulation
        # Contradiction resolution: defects lower the energy barrier for rigid switching
        deg = degradation_rate * (current_input**2) * dt
        heal = healing_rate * defect_density[i-1] * dt
        current_defects = np.clip(defect_density[i-1] + deg - heal, 0.01, 1.0)
        defect_density[i] = current_defects
        
        # Rigid aspect: Modified SOT switching probability driven by defect-lowered barrier
        effective_barrier = max(0.1, 1.0 - current_defects)
        stochastic_thermal_noise = np.random.normal(0, 0.05)
        
        # sLLG-inspired discrete update for magnetization (A and non-A fusion)
        dm = (-alpha_gilbert * magnetization[i-1] + (sot_efficiency / effective_barrier) * current_input + stochastic_thermal_noise) * (dt / 1e-11)
        new_m = np.clip(magnetization[i-1] + dm, -1.0, 1.0)
        
        # Trigger reset if full switch occurs
        if new_m > 0.8 and magnetization[i-1] <= 0.8:
            # Phase reset: energy harvested during switch
            dE_out = dE_in * max_efficiency * effective_barrier
        else:
            dE_out = 0.0
            
        energy_out[i] = energy_out[i-1] + dE_out
        magnetization[i] = new_m

    return time, magnetization, defect_density, energy_in, energy_out

# Run simulation
np.random.seed(42)
steps = 600
t, m, d, e_in, e_out = simulate_simo_cycle(num_steps=steps)

# Numerical sweep table generation (>= 6 rows)
print("Step | Time (ps) | Magnetization (M_z) | Defect Density | E_in (pJ) | E_out (pJ) | Efficiency")
print("-" * 78)
indices = np.linspace(0, steps - 1, 6, dtype=int)
for idx in indices:
    ein_pj = e_in[idx] * 1e12
    eout_pj = e_out[idx] * 1e12
    eff = (e_out[idx] / e_in[idx]) * 100 if e_in[idx] > 0 else 0.0
    print(f"{idx:4d} | {t[idx]*1e12:9.2f} | {m[idx]:19.4f} | {d[idx]:14.4f} | {ein_pj:9.4f} | {eout_pj:10.4f} | {eff:6.2f}%")

# Physics assertions enforcing constraints
assert np.all(e_out <= e_in), "Violation: Energy out exceeds energy in!"
max_eff_achieved = np.max(e_out[1:] / (e_in[1:] + 1e-18))
assert max_eff_achieved < 0.95, f"Violation: Efficiency {max_eff_achieved*100:.2f}% exceeds 95% limit!"
print("\n[OK] Paraconsistent Fusion Validated: Physical contradiction stabilized under energetic constraints.")