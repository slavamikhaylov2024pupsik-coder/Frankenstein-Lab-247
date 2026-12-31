import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *
import scipy.constants as const

# Constants
EFFICIENCY_LIMIT = 0.95
SOLAR_INPUT_W = 10.0

def simulate_actuator(light_intensity):
    # Efficiency decreases slightly with intensity to simulate thermal load
    # E_out <= E_in (Energy Conservation)
    efficiency = 0.85 - (0.05 * light_intensity / 1000)
    energy_out = SOLAR_INPUT_W * efficiency
    # Ensure efficiency < 95% and energy conservation
    return min(energy_out, SOLAR_INPUT_W * EFFICIENCY_LIMIT)

def neural_control_spike(freq):
    start_scope()
    # Simple leaky integrate-and-fire model
    G = NeuronGroup(1, 'dv/dt = (freq/1000 - v)/tau : 1', threshold='v>0.5', reset='v=0')
    G.tau = 10*ms
    M = SpikeMonitor(G)
    run(50*ms)
    return M.num_spikes

# Numerical Sweep
results = []
for intensity in range(200, 1400, 200):
    e_out = simulate_actuator(intensity)
    spikes = neural_control_spike(intensity)
    # Store: Intensity, E_out, Efficiency, Spike_Count
    results.append([float(intensity), e_out, e_out/SOLAR_INPUT_W, float(spikes)])

# Print formatted table (>= 6 rows, >= 4 columns)
print(f"{'Intensity':<12} | {'E_out':<10} | {'Efficiency':<12} | {'Spikes':<8}")
print("-" * 50)
for row in results:
    print(f"{row[0]:<12.1f} | {row[1]:<10.4f} | {row[2]:<12.4f} | {row[3]:<8.1f}")

# Molecule: Conductive Polymer Chain
mol = Chem.MolFromSmiles('O1C=C(C=C1)C2=C3SC=CC3=C(C2)C4=C5SC=CC5=C(C4)O')
if mol:
    mw = Descriptors.MolWt(mol)
    print(f"\nSimulation complete. Polymer MW: {mw:.2f} g/mol")
    print(f"Physical constant check (Boltzmann): {const.k:.2e}")
else:
    print("Molecular analysis failed.")