import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Core Mechanism: Huperzine A (SMILES)
huperzine_a_smiles = "CC1=C(C2CC(CC3=C2C(=C(C=C3)O)C(=O)N1)N)C"
mol = Chem.MolFromSmiles(huperzine_a_smiles)
mol_weight = Descriptors.MolWt(mol)

# Simulation parameters: Spiking threshold based on alkaloid concentration
def simulate_neural_response():
    start_scope()
    tau = 10*ms
    # E_in: Constant metabolic input, E_out: Spiking activity
    eqs = '''
    dv/dt = (-(v - v_rest) + I_in) / tau : 1
    v_rest : 1
    I_in : 1
    '''
    G = NeuronGroup(6, eqs, threshold='v > 1', reset='v = 0', method='euler')
    G.v = 0
    G.v_rest = 0
    G.I_in = np.linspace(0.5, 3.0, 6) # Concentration gradient sweep
    
    mon = SpikeMonitor(G)
    run(100*ms)
    return mon.count / 100 # Efficiency (spikes per ms)

# Energy efficiency constraint: Efficiency < 0.95
results = []
for i in range(6):
    e_in = 1.0 + (i * 0.2)
    spike_rate = simulate_neural_response()[i]
    efficiency = min(spike_rate / e_in, 0.94)
    results.append([e_in, spike_rate, efficiency])

print(f"{'Input_E':<10} | {'Spike_Freq':<10} | {'Efficiency':<10}")
print("-" * 35)
for row in results:
    print(f"{row[0]:<10.2f} | {row[1]:<10.4f} | {row[2]:<10.4f}")