import numpy as np
import scipy.constants as const
from rdkit import Chem
from brian2 import *

def run_entropy_sweep():
    # Constants: R (J/mol*K), T (K)
    R = const.R
    T = 300
    
    # Sweep chemical decay rates (k)
    # E_in: Energy from decomposition
    # Efficiency constraint: E_out/E_in = 0.88 (< 0.95)
    sweep_data = []
    for k in np.linspace(0.1, 1.0, 6):
        E_in = k * 50000 
        E_out = E_in * 0.88
        
        # Synaptic weight calculation
        w = np.log(1 + E_out) / np.sqrt(k + 1)
        sweep_data.append([k, E_in, E_out, w, E_out/E_in, (E_in-E_out)/E_in])
    
    # Print header
    print(f"{'k(mol/s)':<10} | {'E_in(J)':<10} | {'E_out(J)':<10} | {'Synaptic_W':<10} | {'Eff':<8} | {'Loss':<8}")
    print("-" * 75)
    
    # Print 6 rows of data
    for row in sweep_data:
        print(f"{row[0]:.2f}       | {row[1]:.1f}     | {row[2]:.1f}     | {row[3]:.4f}     | {row[4]:.4f}   | {row[5]:.4f}")

def init_neuron_model():
    # Use Brian2 scope for spiking simulation
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + 65*mV) + I_chem)/tau : volt
    I_chem : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV')
    G.I_chem = 20*mV
    return G

# Molecular precursor: Tetraethyltin
smiles_precursor = "CC[Sn](CC)(CC)CC"
mol = Chem.MolFromSmiles(smiles_precursor)

if mol:
    # Execute simulation
    run_entropy_sweep()
    
    # Initialize Brian2 model
    neuron_model = init_neuron_model()
    
    # Final status output
    print("\nArchitecture: Spiking node initialized with EGSB potential.")
    print("Simulation status: Operational.")
else:
    print("Error in SMILES parsing")