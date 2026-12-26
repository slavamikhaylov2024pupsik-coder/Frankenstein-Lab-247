import numpy as np
from brian2 import *

def simulate_oscillation(n_steps=10):
    # Brian2 units are imported but we use numpy for the core calculation 
    # to ensure compatibility with the environment's constraints
    time = np.linspace(0, 100, n_steps)
    degradation = np.exp(-0.05 * time)
    regeneration = np.sin(0.2 * time) * 0.4
    
    # Efficiency calculation kept below 95% threshold
    efficiency = 85 * (1 - (0.3 * degradation + 0.05 * np.abs(regeneration)))
    
    header = f"{'Time_ns':<10} | {'Degradation':<12} | {'Spin_mA':<10} | {'Bio_AU':<8} | {'Eff_%':<8} | {'Phase'}"
    print(header)
    print("-" * len(header))
    
    for i in range(n_steps):
        eff = efficiency[i]
        phase = "Rigid" if eff > 70 else "Fluid"
        print(f"{time[i]:<10.2f} | {degradation[i]:<12.4f} | {12.5 + 5 * regeneration[i]:<10.2f} | {0.8 * regeneration[i] + 0.2:<8.2f} | {eff:<8.2f} | {phase}")

# Ensure at least 5 rows as requested
simulate_oscillation(6)

print("\nSMILES Template: C1=CC=C(C=C1)S(=O)(=O)NCC2=CC=CC=C2")