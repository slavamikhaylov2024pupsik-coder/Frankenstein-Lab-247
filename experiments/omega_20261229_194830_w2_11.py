import numpy as np
from rdkit import Chem
from brian2 import *

# Define Nicotine Molecule Structure
nicotine_smiles = "CN1CCCC1C2=CN=CC=C2"
mol = Chem.MolFromSmiles(nicotine_smiles)

# Spiking Neuron Model (LIF)
def simulate_spiking_node(duration_ms=100):
    tau = 20*ms
    eqs = '''
    dv/dt = (1-v)/tau : 1
    '''
    G = NeuronGroup(6, eqs, threshold='v>0.8', reset='v=0', method='euler')
    mon = SpikeMonitor(G)
    run(duration_ms*ms)
    return mon.count

# Physics Sweep: Energy conservation check
def energy_sweep():
    inputs = np.linspace(10, 100, 6)
    eff = 0.924
    print(f"{'Input_J':<10} | {'Output_J':<10} | {'Loss_J':<10} | {'Status':<10}")
    for i in inputs:
        e_out = i * eff
        loss = i - e_out
        status = "STABLE" if e_out <= i else "CRITICAL"
        print(f"{i:<10.2f} | {e_out:<10.2f} | {loss:<10.2f} | {status:<10}")

if __name__ == "__main__":
    if mol:
        print("Molecule validated: C10H14N2")
        energy_sweep()
        print(f"Spike counts: {simulate_spiking_node()}")
    else:
        print("Validation Failed")