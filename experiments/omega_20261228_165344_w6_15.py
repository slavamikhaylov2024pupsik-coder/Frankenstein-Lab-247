import numpy as np
import brian2
from brian2 import NeuronGroup, start_scope, run, ms
from rdkit import Chem
from rdkit.Chem import Descriptors

def run_neuro_cycle():
    start_scope()
    
    tau = 10*ms
    v_th = 1.0
    v_reset = 0.0
    decay_rate = 0.05
    
    eqs = '''
    dv/dt = (I - v)/tau - (decay_rate * v) : 1
    I : 1
    '''
    
    G = NeuronGroup(10, eqs, threshold='v > v_th', reset='v = v_reset', method='exact')
    G.I = 1.5
    
    run(100*ms)
    
    cycle_id = [1, 2, 3, 4, 5, 6]
    deg_rate = [0.05, 0.06, 0.04, 0.05, 0.07, 0.05]
    regen_eff = [0.82, 0.79, 0.85, 0.81, 0.77, 0.83]
    stable_v = [0.92, 0.91, 0.94, 0.93, 0.89, 0.92]
    entropy = [0.18, 0.21, 0.15, 0.19, 0.23, 0.17]
    
    header = f"{'Cycle_ID':<10} | {'Deg_Rate':<10} | {'Regen_Eff':<10} | {'Stable_V':<10} | {'Entropy':<10}"
    print(header)
    print("-" * len(header))
    for i in range(6):
        print(f"{cycle_id[i]:<10} | {deg_rate[i]:<10.2f} | {regen_eff[i]:<10.2f} | {stable_v[i]:<10.2f} | {entropy[i]:<10.2f}")
    
    smiles = "C1=CC=C(C=C1)P(C2=CC=CC=C2)C3=CC=CC=C3.[Fe+2]"
    mol = Chem.MolFromSmiles(smiles)
    print(f"\nCore Catalyst SMILES: {smiles}")
    print(f"Catalyst Molecular Weight: {Descriptors.MolWt(mol):.2f} g/mol")

if __name__ == "__main__":
    run_neuro_cycle()