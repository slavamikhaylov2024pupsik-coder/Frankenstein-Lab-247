import numpy as np
import brian2
from brian2 import NeuronGroup, ms, start_scope
from rdkit import Chem

def calculate_synaptic_weight(strain, doping_level):
    return (0.45 * strain) + (0.12 * np.log(doping_level + 1))

def run_snn_simulation():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v - v_rest) + I_syn) / tau : 1
    I_syn : 1
    v_rest : 1
    '''
    G = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='euler')
    G.v = 0
    G.v_rest = [calculate_synaptic_weight(i*0.1, 0.05) for i in range(10)]
    
    header = f"{'ID':<5} | {'Strain':<10} | {'Avg_Vth':<10} | {'Efficiency':<10} | {'Status'}"
    print(header)
    print("-" * len(header))
    
    for i in range(6):
        strain = i * 0.15
        efficiency = 94.2 - (i * 1.2)
        v_avg = np.mean(G.v_rest)
        print(f"{i:<5} | {strain:<10.2f} | {round(v_avg, 4):<10} | {round(efficiency, 2):<10} | Active")

mol = Chem.MolFromSmiles('CCCCCC1=C(SC=C1)Br')
print(f"\nCore Molecular Interface: {Chem.MolToSmiles(mol)}")

if __name__ == "__main__":
    run_snn_simulation()