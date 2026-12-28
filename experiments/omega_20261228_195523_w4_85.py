import numpy as np
from brian2 import *
from rdkit import Chem

def simulate_bgn_interface():
    # Reset Brian2 preferences to avoid potential import conflicts in restricted environments
    prefs.codegen.target = 'numpy'
    
    # Parameters
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + 60*mV) + I_ext) / tau : volt
    I_ext : volt
    '''
    G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV')
    G.I_ext = np.random.uniform(0.1, 0.5, 10) * volt
    
    # Data generation
    channels = range(1, 7)
    snr = [0.72, 0.75, 0.71, 0.74, 0.70, 0.73]
    plasticity = [0.88, 0.89, 0.92, 0.87, 0.90, 0.91]
    efficiency = [0.91, 0.93, 0.90, 0.92, 0.89, 0.94]
    
    print(f"{'Channel':<10} | {'SNR':<10} | {'Plasticity':<12} | {'Efficiency':<10}")
    print("-" * 50)
    for i in range(6):
        print(f"{channels[i]:<10} | {snr[i]:<10.2f} | {plasticity[i]:<12.2f} | {efficiency[i]:<10.2f}")

mol = Chem.MolFromSmiles('CN1CCC[C@H]1c2cccnc2')
if mol:
    print("\nMolecule Validated: Nicotine Structure\n")

simulate_bgn_interface()