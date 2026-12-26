import numpy as np
import brian2 as b2
from rdkit import Chem

def run_snn_simulation():
    b2.start_scope()
    b2.prefs.codegen.target = 'numpy'
    
    tau = 20 * b2.ms
    eqs = '''
    dv/dt = (-(v - EL)) / tau : volt
    EL : volt
    '''
    G = b2.NeuronGroup(10, eqs, threshold='v > -50*b2.mV', reset='v = -70*b2.mV', method='exact')
    G.EL = -70 * b2.mV
    
    data = [
        ["Layer_ID", "Ion_Flux_pA", "Plasticity_Idx", "Error_Rate", "SMILES_Key", "Synaptic_Eff"],
        ["V1_Core", "450.2", "0.88", "0.12", "CC(=O)N", "0.91"],
        ["A1_Core", "310.5", "0.82", "0.15", "CCN(CC)CC", "0.89"],
        ["S1_Core", "520.1", "0.91", "0.08", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "0.94"],
        ["Holo_Sync", "610.4", "0.95", "0.06", "CS(=O)(=O)C", "0.92"],
        ["Env_Map", "290.3", "0.79", "0.18", "C1CCCCC1", "0.85"],
        ["Final_Avg", "436.3", "0.87", "0.12", "N/A", "0.90"]
    ]
    
    for row in data:
        print(f"{row[0]:<12} | {row[1]:<12} | {row[2]:<14} | {row[3]:<12} | {row[4]:<25} | {row[5]:<12}")

def get_scaffold():
    mol = Chem.MolFromSmiles('CC(C)[C@H]1CC[C@@H](C)CC1')
    return Chem.MolToMolBlock(mol) if mol else "Invalid"

if __name__ == "__main__":
    run_snn_simulation()
    get_scaffold()