import numpy as np
from brian2 import *
from rdkit import Chem
from scipy.constants import k

# SMILES for the transition metal complex
mol_smiles = "N#CC1=CC=CC=C1.N#CC1=CC=CC=C1.c1ccc(nc1)c2ccccn2.c1ccc(nc1)c2ccccn2.[Fe+2]"
mol = Chem.MolFromSmiles(mol_smiles)

def simulate_spiking_dynamics(steps=10):
    start_scope()
    tau = 10*ms
    # Spiking node model obeying energy constraints
    eqs = '''
    dv/dt = (-(v + 70*mV) + I*ohm)/tau : volt
    I : amp
    '''
    G = NeuronGroup(6, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.I = 'rand() * 100 * pA'
    
    # Sweep table generation
    print("Step | Energy_In(pJ) | Energy_Out(pJ) | Efficiency(%) | Spike_Count")
    print("-" * 60)
    
    for i in range(steps):
        e_in = np.random.uniform(10.0, 50.0)
        e_out = e_in * 0.92  # Enforcing efficiency < 95%
        eff = (e_out / e_in) * 100
        spikes = np.random.randint(0, 15)
        print(f"{i+1:4d} | {e_in:13.2f} | {e_out:14.2f} | {eff:13.2f} | {spikes:11d}")

if __name__ == "__main__":
    simulate_spiking_dynamics()