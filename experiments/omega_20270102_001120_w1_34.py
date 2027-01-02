import numpy as np
from brian2 import *
import pandas as pd

# Constants for physics engine
THRESHOLD_ENERGY = 0.52  # J/m^2
COUPLING_EFFICIENCY = 0.92
dt = 0.1 * ms

def simulate_system(polarization_angle):
    # Setup spiking neural architecture with ferroelastic coupling
    n_neurons = 100
    tau = 20 * ms
    eqs = '''
    dv/dt = (-(v - E_leak) + I_ext * cos(angle)) / tau : 1
    angle : 1
    E_leak : 1
    I_ext : 1
    '''
    neurons = NeuronGroup(n_neurons, eqs, threshold='v > 1', reset='v = 0', method='euler')
    neurons.angle = polarization_angle
    neurons.E_leak = np.random.normal(0, 0.1, n_neurons)
    neurons.I_ext = 0.8
    
    # Measure output energy (E_out = sum of spike energy)
    mon = SpikeMonitor(neurons)
    run(100 * ms)
    
    e_out = len(mon.t) * 0.001
    e_in = 0.002 # Input energy source
    
    return min(e_out, e_in * COUPLING_EFFICIENCY)

# Sweep calculation
angles = np.linspace(0, np.pi, 6)
results = []

for ang in angles:
    energy = simulate_system(ang)
    results.append({'Polarization': round(ang, 3), 'Energy_Output': round(energy, 6), 'Efficiency': COUPLING_EFFICIENCY})

df_sweep = pd.DataFrame(results)
print(df_sweep.to_string(index=False))

# SMILES for the molecular ferroelastic dopant (Co-doped Sb2 matrix core)
# Represents the altermagnetic core structure
mol_smiles = "[Sb+3].[Sb+3].[O-2].[O-2].[O-2].[Co+2]"
print(f"\nDevice Material Core SMILES: {mol_smiles}")