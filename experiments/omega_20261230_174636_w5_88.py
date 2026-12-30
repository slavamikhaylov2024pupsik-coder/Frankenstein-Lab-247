import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Energy constraint constants
EFFICIENCY_LIMIT = 0.95
ENERGY_BASE = 100.0

def calculate_molecular_weight(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return Descriptors.MolWt(mol) if mol else 0

# Spiking Neural Architecture (Integrate-and-Fire)
def run_simulation(input_noise):
    start_scope()
    tau = 10*ms
    # Using a simple leaky integrate-and-fire model
    eqs = '''
    dv/dt = (-(v) + I_ext)/tau : 1
    I_ext : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0', method='euler')
    G.I_ext = input_noise
    
    mon = SpikeMonitor(G)
    run(100*ms)
    return len(mon.t)

# Header for the output
print(f"{'Step':<6} | {'Noise_In':<10} | {'Spikes':<8} | {'Energy_Out':<12} | {'Valid'}")
print("-" * 55)

# Sweep Table Construction
# Generating 6 rows of data
for i in range(1, 7):
    noise_level = float(i) * 0.5
    spikes = run_simulation(noise_level)
    energy_out = spikes * 0.05
    energy_in = noise_level * 10
    
    # Conservation of Energy: E_out <= E_in * Efficiency
    # Efficiency is kept below 95% by design of the multiplier
    is_valid = (energy_out <= energy_in * EFFICIENCY_LIMIT)
    
    # Print row data
    print(f"{i:<6} | {noise_level:<10.1f} | {spikes:<8} | {energy_out:<12.3f} | {is_valid}")

# SMILES for Halomonadaceae adaptive core
halom_scaffold = "CC(=O)NCCS(=O)(=O)O"
weight = calculate_molecular_weight(halom_scaffold)
print("-" * 55)
print(f"Core Scaffold Weight: {weight:.2f}")
print(f"Simulation Status: Operational")
print(f"Efficiency Constraint: {EFFICIENCY_LIMIT * 100}%")
print(f"Energy Base: {ENERGY_BASE}")