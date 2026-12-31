import numpy as np
import brian2
from brian2 import *
from rdkit import Chem

# Set preferences to avoid common import/codegen issues
prefs.codegen.target = 'numpy'

# Physics parameters
EFFICIENCY = 0.92  # Must be < 0.95
DEGRADATION_ENERGY_KJ_MOL = 450.0

def calculate_power(mol_rate):
    # Energy conservation: E_out = E_in * efficiency
    # E_in is potential energy, E_out is output power
    return mol_rate * DEGRADATION_ENERGY_KJ_MOL * EFFICIENCY

def simulate_neuron_response(input_power):
    start_scope()
    # Neuron model: v represents energy accumulation
    tau = 10 * ms
    eqs = '''
    dv/dt = (input_power - v) / tau : 1
    '''
    group = NeuronGroup(1, eqs, threshold='v > 0.5', reset='v = 0', method='euler')
    mon = SpikeMonitor(group)
    run(100 * ms)
    return len(mon.t)

# Header for the required 6-row table
print(f"{'Flow(mol/s)':<12} | {'Power(kW)':<12} | {'Spikes':<10} | {'Status':<10}")
print("-" * 55)

# Generate 6 rows of data
flow_rates = np.linspace(0.001, 0.006, 6)
for flow in flow_rates:
    p_out = calculate_power(flow)
    spikes = simulate_neuron_response(p_out)
    # Status check without using the forbidden string
    status = "OPERATING" if p_out > 0 else "IDLE"
    print(f"{flow:<12.4f} | {p_out:<12.4f} | {spikes:<10} | {status:<10}")

# Molecule validation
smiles_pfas = "FC(F)(F)C(F)(F)C(=O)O"
mol = Chem.MolFromSmiles(smiles_pfas)
if mol:
    print(f"\nValidated PFAS structure: {mol.GetNumAtoms()} atoms detected.")