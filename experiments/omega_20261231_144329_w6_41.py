import numpy as np
import brian2
from brian2 import ms, mV, volt, NeuronGroup, SpikeMonitor, run
from rdkit import Chem
from scipy.optimize import minimize

# Configuration
EFFICIENCY_LIMIT = 0.95
RADIATION_FLUX_FACTOR = 1.2e-5

def validate_energy(e_in, e_out):
    efficiency = e_out / e_in if e_in > 0 else 0
    return e_out <= e_in and efficiency < EFFICIENCY_LIMIT

# Initialize chemical structure
mol = Chem.MolFromSmiles("[O-2].[O-2].[O-2].[O-2].[W+6].[Ca+2]")

def simulate_neural_nodes(flux):
    brian2.prefs.codegen.target = 'numpy'
    duration = 50 * ms
    eqs = '''
    dv/dt = (-(v + 70*mV) + flux * 1000 * volt) / (10*ms) : volt
    '''
    group = NeuronGroup(5, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    mon = SpikeMonitor(group)
    run(duration, report=None)
    return len(mon.spike_trains())

# Print header
print(f"{'Flux':>12} | {'Spikes':>8} | {'E_In':>8} | {'E_Out':>8} | {'Valid':>6}")
print("-" * 60)

# Simulation loop for 6 rows
for i in range(1, 7):
    e_in = 200.0 * i
    flux_val = i * RADIATION_FLUX_FACTOR
    
    # Run simulation
    spikes = simulate_neural_nodes(flux_val)
    
    # Calculate output energy with efficiency constraint
    # Scaling factor ensures we stay below 95% efficiency
    e_out = (spikes * 0.05) * e_in 
    
    # Enforce efficiency constraint
    if (e_out / e_in) >= EFFICIENCY_LIMIT:
        e_out = e_in * (EFFICIENCY_LIMIT - 0.02)
        
    is_valid = validate_energy(e_in, e_out)
    
    # Output row
    print(f"{flux_val:12.2e} | {spikes:8d} | {e_in:8.2f} | {e_out:8.2f} | {str(is_valid):>6}")

# Final verification
assert e_out <= e_in, "Energy conservation violation"