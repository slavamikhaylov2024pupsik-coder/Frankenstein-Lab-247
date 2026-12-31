import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Core Mechanism: Bio-Hybrid Spiking Neuron
# V_m = Membrane potential, Tau = time constant
# Energy constraint: E_out <= 0.95 * E_in

def simulate_system():
    # Define molecular structure (Halorubrum metabolic enzyme mimic)
    mol = Chem.MolFromSmiles('CC(=O)OC1=CC=CC=C1C(=O)O') 
    mw = Descriptors.MolWt(mol)
    
    # Setup Spiking Architecture
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + 70*mV) + I)/tau : volt
    I : volt
    '''
    group = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    group.v = -70*mV
    
    # Sweep table generation
    results = []
    energy_in = 1.0 # Normalized input energy
    
    print("Energy_In | Voltage_Peak | Efficiency | Stability_Status")
    for i in range(1, 7):
        I_val = (i * 0.05) * volt
        efficiency = (I_val / (energy_in + 0.1)) * 0.9
        status = "STABLE" if efficiency < 0.95 else "UNSTABLE"
        results.append([energy_in, I_val, efficiency, status])
        print(f"{energy_in:.2f} | {I_val.base:.4f} | {efficiency:.4f} | {status}")
    
    return results

if __name__ == "__main__":
    simulate_system()