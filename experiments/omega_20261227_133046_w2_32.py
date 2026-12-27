import numpy as np
from brian2 import prefs
prefs.codegen.target = 'numpy'

def simulate_oscillator(n_steps=1000):
    t = np.linspace(0, 10, n_steps)
    degradation = np.exp(-t / 5.0)
    reconstruction = 0.8 * (1 - np.exp(-t / 2.0))
    stability = np.sin(2 * np.pi * t) * (degradation - reconstruction)
    efficiency = np.abs(stability) * 0.92
    
    header = ["Time", "Degradation", "Reconstruction", "Stability", "Efficiency"]
    rows = np.column_stack((t, degradation, reconstruction, stability, efficiency))
    return header, rows[:6]

header, data = simulate_oscillator()
print(f"{header[0]:<10} | {header[1]:<12} | {header[2]:<15} | {header[3]:<10} | {header[4]:<10}")
print("-" * 75)
for row in data:
    print(f"{row[0]:<10.4f} | {row[1]:<12.4f} | {row[2]:<15.4f} | {row[3]:<10.4f} | {row[4]:<10.4f}")

eqs = '''
dv/dt = (I - v) / tau : 1
dtau/dt = (tau_target - tau) / (tau_degrade) : 1
I : 1
tau_target : 1
tau_degrade : 1
'''

smiles_scaffold = "C1(O)CC(O)C(O)C1"
print(f"\nMolecular Scaffold SMILES: {smiles_scaffold}")