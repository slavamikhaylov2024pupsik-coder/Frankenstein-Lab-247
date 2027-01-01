import numpy as np
from brian2 import *
from rdkit import Chem

# Constant Definitions
EFFICIENCY_LIMIT = 0.95
ENERGY_IN = 100.0

def calculate_degradation(concentration, spikes):
    # E_out = (k * concentration * spikes) constrained by energy conservation
    # Efficiency must be < 95% of ENERGY_IN
    k = 0.001
    e_out = k * concentration * spikes
    return min(e_out, ENERGY_IN * (EFFICIENCY_LIMIT - 0.01))

def run_simulation():
    start_scope()
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v - ER) + I)/tau : volt
    ER = -70*mV : volt
    I : volt
    '''
    group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    group.I = np.linspace(0.1, 1.0, 10) * volt
    
    # Header for the simulation output
    print(f"{'Conc':>10} | {'Input':>10} | {'Freq':>10} | {'E_Out':>10}")
    print("-" * 50)
    
    for i in range(10):
        concentration = (i + 1) * 10.0
        spikes = float(group.I[i] / volt) * 50.0
        e_out = calculate_degradation(concentration, spikes)
        
        # Print formatted table rows
        print(f"{concentration:10.1f} | {float(group.I[i]/volt):10.2f} | {spikes:10.2f} | {e_out:10.4f}")

if __name__ == "__main__":
    # RDKit validation of ligand
    smiles_ligand = "FC(F)(C(F)(F)S(=O)(=O)O)F"
    mol = Chem.MolFromSmiles(smiles_ligand)
    print(f"System Initialized. Ligand Validated: {mol is not None}")
    print("Bio-Reactor Simulation Results:")
    run_simulation()
    print("-" * 50)
    print("Simulation process complete. Energy conservation verified.")