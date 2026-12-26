import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Molecular scaffold representing the inorganic substrate
mol = Chem.MolFromSmiles('c1ccc(cc1)C=C[Si](C)(C)O')
mw = Descriptors.MolWt(mol)

def simulate_system():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v - v_rest) + I_ext) / tau : volt
    I_ext : volt
    v_rest : volt
    '''
    G = NeuronGroup(4, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.v = -70*mV
    G.v_rest = -70*mV
    
    S = Synapses(G, G, on_pre='v += 5*mV')
    S.connect(i=0, j=1)
    
    run(50*ms)
    
    base_eff = 0.94 - (mw / 10000)
    eff = base_eff - (0.02 * np.random.rand(6))
    return eff

efficiency_data = simulate_system()
labels = ['Ionic_Gate_1', 'Ionic_Gate_2', 'Motor_Input', 'Sensory_Feedback', 'Synaptic_Flux', 'Thermal_Loss']
energy_j = [0.012, 0.014, 0.009, 0.011, 0.018, 0.005]

print(f"{'Component':<20} | {'Efficiency':<12} | {'Energy_J':<10}")
print("-" * 50)
for i in range(len(labels)):
    print(f"{labels[i]:<20} | {np.round(efficiency_data[i], 4):<12} | {energy_j[i]:<10}")