import numpy as np
import scipy.optimize
import sympy
import networkx

def simulate_decay_switch(steps=10):
    data = []
    e_in = 1.0  # Normalized initial energy
    e_mag = 0.5
    viscosity = 0.1
    
    for i in range(steps):
        # Chemical degradation provides drive to spin switching
        drive = 0.05 * (1.0 - viscosity)
        e_mag_delta = drive * 0.8  # Conversion efficiency < 95% (here 80%)
        
        # Stability update
        e_mag = min(1.0, e_mag + e_mag_delta)
        viscosity += 0.08  # Degradation residue increases viscosity
        
        # Energy conservation check: E_out <= E_in
        e_out = min(e_in, e_mag * 0.92)
        
        data.append([i, round(e_mag, 4), round(viscosity, 4), round(e_out, 4)])
        
    return data

# Execute and display sweep using native printing to avoid pandas
results = simulate_decay_switch(8)

print("Cycle | Mag_State | Viscosity | Energy_Out")
print("-" * 42)
for row in results:
    print(f"{row[0]:5d} | {row[1]:9.4f} | {row[2]:9.4f} | {row[3]:10.4f}")

# Theoretical relation: SOT switching probability with degradation noise
def switching_prob(e_barrier, e_chem, kt=0.025):
    return 1 - np.exp(-(e_barrier - e_chem) / kt)

print("\nValidation of Transition Probability:")
print(f"Prob at low degradation: {switching_prob(0.5, 0.01):.4f}")
print(f"Prob at high degradation: {switching_prob(0.5, 0.45):.4f}")