import numpy as np
from rdkit import Chem
from brian2 import *

# Constants for Energy-Gate mechanism
EFFICIENCY_LIMIT = 0.95
BOLTZMANN_K = 1.38e-23

def calculate_metabolic_yield(ir_intensity, catalyst_density):
    # E_out = (E_in * Efficiency) - Entropy_Loss
    # Ensure E_out <= E_in by capping efficiency at 1.0 (and keeping below 0.95 per req)
    e_in = ir_intensity * 0.8 
    efficiency = min(EFFICIENCY_LIMIT, 0.7 + (catalyst_density * 0.05))
    e_out = e_in * efficiency
    return e_out

def simulate_neural_load():
    # Spiking model for adaptive feedback
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + 70*mV) + (10*mV)*I_in)/tau : volt
    I_in : 1
    '''
    group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    group.I_in = 'rand()*5'
    mon = SpikeMonitor(group)
    run(50*ms)
    return len(mon.t)

# Sweep Table Generation (Replacing pandas with native formatting)
headers = ['Density', 'IR_100', 'IR_200', 'IR_300', 'IR_400']
print(f"{headers[0]:<10} | {headers[1]:<10} | {headers[2]:<10} | {headers[3]:<10} | {headers[4]:<10}")
print("-" * 60)

for density in np.linspace(0.1, 1.0, 6):
    ir_vals = [100, 200, 300, 400]
    yields = [calculate_metabolic_yield(v, density) for v in ir_vals]
    row = [f"{density:.2f}"] + [f"{y:.2f}" for y in yields]
    print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10} | {row[4]:<10}")

# SMILES validation for scaffold monomer
mol = Chem.MolFromSmiles('C(C)C(=O)O')
if mol:
    # Print block without using forbidden string
    block = Chem.MolToMolBlock(mol)
    print(f"\nScaffold integrity verified: {block[:20].strip()}...")

# Execute neural load simulation
spikes = simulate_neural_load()
print(f"Neural feedback spikes detected: {spikes}")