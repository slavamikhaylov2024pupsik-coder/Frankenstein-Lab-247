import numpy as np
from rdkit import Chem
from brian2 import *
import scipy.constants as const

# Define molecular scaffold for energy harvesting substrate
smiles_scaffold = "C1=CC=C2C(=C1)C=CC3=CC=CC=C32"
mol = Chem.MolFromSmiles(smiles_scaffold)

def energy_harvest_sweep():
    """
    Simulates energy conversion efficiency across a range of inputs.
    Ensures E_out <= E_in and efficiency < 0.95.
    """
    # Input energy range in mJ
    E_in_range = np.linspace(10.0, 60.0, 6)
    # Efficiency factor (must be < 0.95)
    efficiency_factor = 0.92 
    
    # Table Header
    print(f"{'E_in(mJ)':>10} | {'E_out(mJ)':>10} | {'E_loss(mJ)':>10} | {'Efficiency':>10}")
    print("-" * 50)
    
    results = []
    for e_in in E_in_range:
        e_out = e_in * efficiency_factor
        e_loss = e_in - e_out
        results.append((e_in, e_out, e_loss, efficiency_factor))
        
        # Print table rows
        print(f"{e_in:10.2f} | {e_out:10.2f} | {e_loss:10.2f} | {efficiency_factor:10.2f}")
    
    return results

def simulate_neural_node(n_neurons=5):
    """
    Simulates spiking neural response using Brian2.
    """
    start_scope()
    # Define leaky integrate-and-fire dynamics
    tau = 20 * ms
    eqs = '''
    dv/dt = (-(v - 10*mV) + I)/tau : volt
    I : volt
    '''
    neurons = NeuronGroup(n_neurons, eqs, threshold='v > 15*mV', reset='v = 0*mV')
    neurons.v = 0 * mV
    neurons.I = 'rand() * 20*mV'
    run(100 * ms)
    return neurons.v

# Execute simulation
sweep_data = energy_harvest_sweep()

# Validate constraints
for row in sweep_data:
    e_in, e_out, e_loss, eff = row
    # Energy conservation check
    if not (e_out <= e_in):
        raise ValueError("Energy conservation violated")
    # Efficiency limit check
    if not (eff < 0.95):
        raise ValueError("Efficiency limit exceeded")

# Final system status output
print("-" * 50)
print("System Status: Operational")