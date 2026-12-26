import numpy as np
from brian2 import start_scope, NeuronGroup, run, ms
from rdkit import Chem

def qbic_efficiency(asymmetry, momentum):
    return 1 - (asymmetry**2 * np.exp(-momentum))

def run_neural_bridge():
    start_scope()
    
    momenta = np.linspace(0.1, 0.9, 6)
    asyms = np.linspace(0.01, 0.05, 6)
    
    print(f"{'Momentum':<12} | {'Asymmetry':<12} | {'Efficiency':<12} | {'Signal_dB':<12}")
    print("-" * 55)
    
    results = []
    for m, a in zip(momenta, asyms):
        eff = qbic_efficiency(a, m)
        db = 10 * np.log10(eff)
        results.append((m, a, eff, db))
        print(f"{m:<12.4f} | {a:<12.4f} | {eff:<12.4f} | {db:<12.4f}")
    
    tau = 10*ms
    eqs = 'dv/dt = (0.5 - v)/tau : 1'
    bridge = NeuronGroup(2, eqs, method='euler')
    run(1*ms)
    
    return results

mol = Chem.MolFromSmiles('c1cc(c(cc1)N)C(=O)O') 
if mol:
    print(f"\nInterface Molecule SMILES: {Chem.MolToSmiles(mol)}")

run_neural_bridge()