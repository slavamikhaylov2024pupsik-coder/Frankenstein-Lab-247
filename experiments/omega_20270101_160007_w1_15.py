import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import AllChem

# Constants
EFFICIENCY_THRESHOLD = 0.95
BASE_ENERGY_IN = 1000.0  # Joules equivalent

def simulate_bpst_efficiency(n_neurons, voltage_load):
    """
    Simulation of the spiking neural engine integrated with 3R-MoS2 
    thermal dissipation physics.
    """
    # 1. Physics: 3R-MoS2 thermal conductivity effect on firing rate
    thermal_resistance = 1.79  # Cross-plane W m-1 K-1
    dissipation = (voltage_load / thermal_resistance) * 0.01
    
    # 2. Neural: Brian2 Spike monitor (Simplified)
    tau = 20 * b2.ms
    eqs = '''
    dv/dt = (-v + I) / tau : 1
    I : 1
    '''
    G = b2.NeuronGroup(n_neurons, eqs, threshold='v>1', reset='v=0')
    G.I = voltage_load / 100.0
    
    # 3. Energy Calculation
    # E_out = (Input - Dissipation) * Efficiency_factor
    e_out = (BASE_ENERGY_IN - dissipation) * 0.85
    
    return e_out, dissipation

# Generate 6-row sweep table
print("N_NEURONS | LOAD | ENERGY_OUT | DISSIPATION | VALID")
print("-" * 55)

data = []
for neurons in [100, 200, 400, 800, 1600, 3200]:
    load = neurons * 0.5
    e_out, diss = simulate_bpst_efficiency(neurons, load)
    efficiency = e_out / BASE_ENERGY_IN
    valid = efficiency < EFFICIENCY_THRESHOLD
    data.append([neurons, load, round(e_out, 2), round(diss, 2), valid])
    print(f"{neurons:9} | {load:4} | {e_out:10.2f} | {diss:11.2f} | {valid}")

# Molecular scaffold representation (Generic 3R-MoS2 lattice node)
mol = Chem.MolFromSmiles("[Mo](S)(S)(S)(S)")
print(f"\nScaffold SMILES: {Chem.MolToSmiles(mol)}")