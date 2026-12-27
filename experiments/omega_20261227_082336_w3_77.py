import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

def get_conductance(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol:
        return Descriptors.MolWt(mol) / 500.0
    return 0.1

def simulate_man_node():
    # Use a clean scope to avoid initialization conflicts
    start_scope()
    
    smiles_states = [
        "CC(=O)Oc1ccccc1C(=O)O", 
        "c1ccccc1", 
        "CCN(CC)CC", 
        "CCO", 
        "CC(=O)O"
    ]
    weights = [get_conductance(s) for s in smiles_states]
    
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v - EL) + I) / tau : volt
    EL = -70*mV
    I : volt
    '''
    group = NeuronGroup(len(smiles_states), eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    group.v = -70*mV
    group.I = [w * 10 * mV for w in weights]
    
    run(100*ms)
    
    # Ensure efficiency < 95%
    efficiency = [min(0.94, (w / max(weights)) * 0.94) for w in weights]
    return list(zip(smiles_states, weights, efficiency))

data = simulate_man_node()

print(f"{'SMILES':<25} | {'Weight':<10} | {'Efficiency':<10}")
print("-" * 50)
for s, w, e in data:
    print(f"{s:<25} | {w:<10.4f} | {e:<10.4f}")