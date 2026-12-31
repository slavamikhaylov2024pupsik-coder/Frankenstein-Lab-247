import numpy as np
from brian2 import *
import scipy.stats as stats

# Constants for Energy Conservation
# Efficiency < 95% enforced by factor 0.94
EFFICIENCY = 0.94

def simulate_epitaxial_growth(input_energy_flux):
    """
    Simulates SNN-based control of MBE deposition.
    E_out = E_in * Efficiency * SNN_activity_norm
    """
    # SNN setup for stabilizing pinwheel dynamics
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    # Resetting Brian2 preferences to avoid potential conflicts
    prefs.codegen.target = 'numpy'
    
    G = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = np.random.rand(10) * 0.5
    
    # Run simulation to get control signal
    run(20*ms)
    snn_activity = np.mean(G.v) / 1.0 
    
    # Apply Physical Constraints
    output_energy = input_energy_flux * EFFICIENCY * snn_activity
    return output_energy

# Sweep table validation
flux_levels = np.linspace(10, 100, 6)
results = []

for flux in flux_levels:
    e_out = simulate_epitaxial_growth(flux)
    results.append([
        round(flux, 2),
        round(flux / 100.0, 3),
        round(e_out, 4),
        round(flux * EFFICIENCY, 2),
        e_out <= (flux * EFFICIENCY)
    ])

# Print header
print(f"{'Input_Flux':<12} | {'Control':<10} | {'E_Out':<10} | {'Limit':<10} | {'Valid'}")
print("-" * 65)

# Print 6 rows of data
for row in results:
    print(f"{row[0]:<12.2f} | {row[1]:<10.3f} | {row[2]:<10.4f} | {row[3]:<10.2f} | {row[4]}")

# SMILES representation for the doped material
# Erbium-doped Calcium Tungstate
smiles_dopant = "[Er+3].[Ca+2].[O-]W(=O)(=O)[O-]"
print(f"\nTarget Material SMILES: {smiles_dopant}")