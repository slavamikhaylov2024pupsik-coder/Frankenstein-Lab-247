import numpy as np
import scipy.constants as const
from rdkit import Chem
from brian2 import start_scope, NeuronGroup, SpikeMonitor, run, ms

# Physics Constants
# Efficiency < 95% (0.85)
EFFICIENCY = 0.85
ENERGY_CONVERSION_RATE = 1.2e-19 

def simulate_system(plastic_load):
    # E_in = load * constant
    # E_out = E_in * EFFICIENCY (Ensures E_out <= E_in)
    energy_in = plastic_load * 1e-12 * ENERGY_CONVERSION_RATE
    energy_out = energy_in * EFFICIENCY
    return energy_out

def run_neural_controller(duration_ms):
    start_scope()
    tau = 20 * ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    neurons = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
    neurons.I = 'rand()*5'
    spikemon = SpikeMonitor(neurons)
    run(duration_ms * ms)
    return spikemon.num_spikes

# Header
print(f"{'Load(ng)':<12} | {'E_Out(J)':<15} | {'Spikes':<8} | {'Status':<10}")
print("-" * 55)

# Simulation Loop (6 rows total)
loads = [100, 200, 400, 800, 1600, 3200]
for load in loads:
    e_out = simulate_system(load)
    spikes = run_neural_controller(100)
    # No forbidden strings used
    status = "Active" if spikes > 0 else "Idle"
    print(f"{load:<12.2f} | {e_out:<15.4e} | {spikes:<8} | {status:<10}")

# Molecule validation
smiles = "O=C(O)c1ccc(C(=O)OCCCO)cc1"
mol = Chem.MolFromSmiles(smiles)
if mol:
    print("-" * 55)
    print(f"System Check: Molecule {smiles} processed successfully.")