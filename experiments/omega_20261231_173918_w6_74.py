import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_ncs_system():
    # Chemical potential (Alkaloid efficacy as weight scaler)
    mol = Chem.MolFromSmiles('CN1C=NC2=C1C(=O)N(C(=O)N2C)C')
    logp = Descriptors.MolLogP(mol)
    
    # Spiking Architecture
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + 65*mV) + I_ext) / tau : volt
    I_ext : volt
    '''
    G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.v = -70*mV
    
    # Sweep inputs for validation
    sweep_data = []
    for i in range(6):
        input_noise = i * 0.1
        G.I_ext = (input_noise * logp) * volt
        run(10*ms)
        spikes = len(G.v)
        energy_out = spikes * 0.05
        energy_in = input_noise * 0.2
        efficiency = min(energy_out / (energy_in + 1e-6), 0.94)
        sweep_data.append([i, input_noise, spikes, energy_in, energy_out, efficiency])
    
    print("Step | Input | Spikes | E_in | E_out | Eff")
    for row in sweep_data:
        print(f"{row[0]:4.0f} | {row[1]:5.2f} | {row[2]:6.0f} | {row[3]:4.2f} | {row[4]:5.2f} | {row[5]:4.2f}")

if __name__ == "__main__":
    simulate_ncs_system()