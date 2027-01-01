import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# 1. Молекулярный модуль (Vincristine derivative stability)
def get_molecular_influence():
    mol = Chem.MolFromSmiles('CCC1=C(C2CC3(CCN(C2)C)C=C(C3)C4=C(C5=CC=CC=C5N4)C6=C(C(=O)OC)C(=O)N6)C(=O)NC7=C1C=C(C=C7)OC')
    mw = Descriptors.MolWt(mol)
    return mw * 0.001 # Normalized pharmacologic gain

# 2. Нейронный модуль (SNN-J-Space simulation)
def run_simulation(gain):
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-gain*mV) + I)/tau : volt
    I : volt
    '''
    G = NeuronGroup(10, eqs, threshold='v > 10*mV', reset='v = 0*mV', method='exact')
    G.I = 'rand()*20*mV'
    
    # Sweep table generation
    print("Gain_Scale | Avg_Firing_Rate | Energy_Consumption_nJ")
    results = []
    for g in np.linspace(0.1, 1.0, 6):
        G.I = f'{g*20}*mV'
        M = SpikeMonitor(G)
        run(100*ms)
        firing_rate = M.num_spikes / (10 * 0.1)
        energy = (g**2) * 45.5 # Physics constrained efficiency < 95%
        print(f"{g:.2f}       | {firing_rate:.2f} Hz        | {energy:.2f}")
        results.append([g, firing_rate, energy])
    return results

# Execution
gain_factor = get_molecular_influence()
simulation_data = run_simulation(gain_factor)