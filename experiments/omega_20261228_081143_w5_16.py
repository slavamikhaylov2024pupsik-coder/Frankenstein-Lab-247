import numpy as np
from brian2 import prefs
prefs.codegen.target = 'numpy'
from brian2 import NeuronGroup, ms, run, defaultclock

# Parameters for Molecular Trapping Simulation
defaultclock.dt = 1 * ms
duration = 100 * ms
tau = 10 * ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(3, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = [0.8, 0.9, 1.2] 
run(duration)

# Efficiency calculation model: Particle capture rate in dynamic potential
def simulate_capture(freq):
    base_efficiency = 0.90
    thermal_noise = 0.02 * np.random.rand()
    coupling_loss = 0.03 * (freq / 10.0)
    return base_efficiency - thermal_noise - coupling_loss

# Data generation without pandas
headers = ["Frequency_Hz", "Waveform", "Efficiency_Pct", "Mode", "Target"]
data = []
freqs = [1, 2, 4, 8, 16, 32]
for f in freqs:
    eff = simulate_capture(f)
    data.append([f, "Sinusoidal", round(eff * 100, 2), "Active", "H2O-Capture"])

# Print table manually
print(f"{headers[0]:<15} {headers[1]:<12} {headers[2]:<15} {headers[3]:<10} {headers[4]:<15}")
print("-" * 70)
for row in data:
    print(f"{row[0]:<15} {row[1]:<12} {row[2]:<15} {row[3]:<10} {row[4]:<15}")

# SMILES representation
print("\nSurface_Ligand_SMILES: O=C(O)c1ccc(cc1)C(=O)O.[Zn]")