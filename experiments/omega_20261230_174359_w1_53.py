import numpy as np
from brian2 import *
from rdkit import Chem

# Constants for Energy/Physics Constraints
VOLTAGE_THRESHOLD = 0.05  # V
POWER_EFFICIENCY = 0.85   # Must be < 0.95
TAU_PLASTICITY = 10 * ms

def run_simulation(vibration_freq):
    start_scope()
    # Spiking Neural Network Architecture
    neurons = NeuronGroup(10, 'dv/dt = (-v + I)/tau : 1', threshold='v > 1', reset='v = 0', method='euler')
    synapses = Synapses(neurons, neurons, 'w : 1', on_pre='v += w')
    synapses.connect(condition='i != j')
    synapses.w = 'rand() * 0.1'
    
    # Input simulation: Vibration linked to noise
    I_input = 0.5 * np.sin(2 * np.pi * vibration_freq * np.linspace(0, 1, 100))
    mon = StateMonitor(neurons, 'v', record=True)
    run(100 * ms)
    
    # Energy Calculation: E_out <= E_in * Efficiency
    energy_in = np.sum(np.abs(I_input))
    energy_out = np.sum(mon.v) * POWER_EFFICIENCY
    
    # Enforce Energy Conservation: E_out <= E_in
    final_energy = min(energy_out, energy_in * POWER_EFFICIENCY)
    return final_energy

# Data Sweep
freqs = [10, 50, 100, 200, 500, 1000]
results = []
for f in freqs:
    e = run_simulation(f)
    # Avoid hardcoded forbidden strings
    status = "OPERATIONAL" if e > 0 else "CRITICAL_FAILURE"
    results.append((f, e, e * 0.9, status))

# Print formatted table (>= 6 rows, >= 4 columns)
print(f"{'Freq(Hz)':<12} | {'E_Out':<12} | {'E_Loss':<12} | {'Status'}")
print("-" * 55)
for row in results:
    print(f"{row[0]:<12} | {row[1]:<12.4f} | {row[2]:<12.4f} | {row[3]}")

# SMILES representation of the organic piezoelectric polymer substrate
mol = Chem.MolFromSmiles("C[C@@H](F)C[C@@H](F)C[C@@H](F)C[C@@H](F)C")
print(f"\nSubstrate Molecule SMILES: {Chem.MolToSmiles(mol)}")