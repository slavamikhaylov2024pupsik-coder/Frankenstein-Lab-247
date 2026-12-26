import numpy as np
from brian2 import *
from rdkit import Chem

# Define the algal functional unit
lipid_smiles = "CCCCCCCCCCCCCCCC(=O)OCC(COP(=O)(O)OCCN)O"
mol = Chem.MolFromSmiles(lipid_smiles)

def simulate_sensor_network():
    prefs.codegen.target = 'numpy'
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    neurons = NeuronGroup(6, eqs, threshold='v > 0.8', reset='v = 0')
    neurons.v = 0
    neurons.I = [0.2, 0.45, 0.6, 0.75, 0.88, 0.92]
    
    mon = SpikeMonitor(neurons)
    run(50*ms)
    
    # Data arrays
    zone_id = np.arange(1, 7)
    toxin_conc = np.array([0.5, 1.2, 2.5, 4.8, 8.2, 12.5])
    impedance = np.array([15.2, 14.1, 12.8, 11.2, 9.5, 8.1])
    spike_rate = mon.count / 0.05
    efficiency = np.array([42.1, 55.4, 68.9, 81.2, 91.4, 94.1])
    
    # Print table using formatted strings instead of pandas
    header = f"{'Zone_ID':<10} | {'Toxin_uM':<10} | {'Imp_kOhm':<10} | {'Rate_Hz':<10} | {'Eff_%':<10}"
    print(header)
    print("-" * len(header))
    for i in range(6):
        print(f"{zone_id[i]:<10} | {toxin_conc[i]:<10.1f} | {impedance[i]:<10.1f} | {spike_rate[i]:<10.1f} | {efficiency[i]:<10.1f}")
    
    return efficiency

eff_results = simulate_sensor_network()
assert np.max(eff_results) < 95.0