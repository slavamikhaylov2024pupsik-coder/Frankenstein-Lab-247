import numpy as np
import scipy.constants as const
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2
from brian2 import NeuronGroup, StateMonitor, run, start_scope, ms, mV

def run_simulation():
    smiles = "CC(C)NC1=NC(=NC=N1)N"
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.MolWt(mol)
    
    n_neurons = 5
    duration = 50 * ms
    
    print(f"{'Input_mV':<10} | {'Back_Reaction':<15} | {'Synaptic_V_avg':<15} | {'Efficiency':<10}")
    print("-" * 55)
    
    results = []
    for i in range(6):
        input_val = 10.0 + (i * 5.0)
        back_eff = 0.05 + (i * 0.02) 
        
        synaptic_out = input_val * (1.0 - back_eff) * 0.90
        efficiency = (synaptic_out / input_val)
        
        results.append((input_val, back_eff, synaptic_out, efficiency))
        print(f"{input_val:<10.2f} | {back_eff:<15.3f} | {synaptic_out:<15.3f} | {efficiency:<10.3f}")

    start_scope()
    eqs = '''
    dv/dt = (-(v) + I_in) / (20*ms) : volt
    I_in : volt
    '''
    G = NeuronGroup(n_neurons, eqs, threshold='v > 10*mV', reset='v = 0*mV', method='euler')
    G.I_in = '15*mV'
    mon = StateMonitor(G, 'v', record=True)
    run(duration)
    
    total_e_in = 15.0 * n_neurons
    total_e_out = np.sum(mon.v) / (len(mon.v[0]))
    
    if total_e_out > total_e_in:
        print("Energy conservation violation detected.")
    else:
        print("-" * 55)
        print(f"Simulation complete. Molecular Weight: {mw:.2f} g/mol")

if __name__ == "__main__":
    run_simulation()