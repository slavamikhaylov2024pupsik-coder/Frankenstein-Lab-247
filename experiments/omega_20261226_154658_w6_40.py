import numpy as np
import brian2 as b2
from rdkit import Chem

def simulate_nkr_system():
    b2.prefs.codegen.target = 'numpy'
    
    tau = 20 * b2.ms
    v_rest = -70 * b2.mV
    eqs = '''
    dv/dt = (v_rest - v)/tau : volt
    '''
    
    neuron = b2.NeuronGroup(10, eqs, threshold='v > -50*b2.mV', reset='v = -70*b2.mV', method='exact')
    neuron.v = -70 * b2.mV
    
    cycles = 6
    jitter = np.random.uniform(0.03, 0.08, cycles)
    cycle_time = 0.5 
    efficiencies = [(1 - (j / cycle_time)) * 0.9 for j in jitter]
    
    print(f"{'Cycle_ID':<10} | {'Latency(ms)':<12} | {'Efficiency(%)':<15}")
    print("-" * 45)
    for i in range(cycles):
        print(f"{i+1:<10} | {round(jitter[i]*1000, 2):<12} | {round(efficiencies[i]*100, 2):<15}")

def get_scaffold_smiles():
    return "O1CC2=C(O1)C=C(S2)C3=C4SC=CC4=C(C3)"

if __name__ == "__main__":
    simulate_nkr_system()
    mol = Chem.MolFromSmiles(get_scaffold_smiles())
    if mol:
        print(f"\nConstructed Interface Scaffold SMILES: {Chem.MolToSmiles(mol)}")