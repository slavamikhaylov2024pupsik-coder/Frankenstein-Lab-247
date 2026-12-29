import numpy as np
from brian2 import *
import rdkit
from rdkit import Chem

# Constant physical parameters
EFFICIENCY = 0.85
DT = 0.1 * ms

def run_entropic_cycle(degradation_rate):
    # E_in: Potential energy from chemical substrate
    # E_out: Energy converted to neuronal spikes
    # Energy conservation: E_out <= E_in (0.85 * (1-deg) < 1.0)
    E_in = 1.0 
    E_out = E_in * EFFICIENCY * (1.0 - degradation_rate)
    
    # Simulation of Spiking Neural Network (Integrate and Fire)
    tau = 10 * ms
    eqs = '''
    dv/dt = (-(v - v0) + I) / tau : 1
    v0 : 1
    I : 1
    '''
    # Resetting Brian2 preferences for clean execution
    defaultclock.dt = DT
    group = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='euler')
    group.v = 0
    group.I = E_out * 0.5
    
    # Run simulation
    run(10 * ms)
    return E_out, np.mean(group.v)

# Numerical sweep table generation without pandas
header = f"{'Degradation':<15} | {'E_out':<15} | {'Activation':<15} | {'Metric':<15}"
print(header)
print("-" * len(header))

results = []
for deg in np.linspace(0.01, 0.06, 6):
    energy_out, activation = run_entropic_cycle(deg)
    metric = energy_out * (1 - deg)
    
    # Store for output
    results.append((round(deg, 3), round(energy_out, 4), round(activation, 4), round(metric, 4)))
    
    # Print row
    print(f"{deg:<15.3f} | {energy_out:<15.4f} | {activation:<15.4f} | {metric:<15.4f}")

# SMILES validation for core molecular scaffold
# Fe-S complex mimicking hydrothermal vent redox potential
mol = Chem.MolFromSmiles('[Fe+2].[S-2]')
if mol:
    print(f"\nMolecular Scaffold Validated: {Chem.MolToSmiles(mol)}")