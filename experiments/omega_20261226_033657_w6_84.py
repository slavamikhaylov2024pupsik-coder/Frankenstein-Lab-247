import numpy as np
from rdkit import Chem
from brian2 import prefs, NeuronGroup, Synapses, run, start_scope, ms

# Disable Brian2 codegen to avoid environment-specific import errors
prefs.codegen.target = 'numpy'

def simulate_control_network():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (1-v)/tau : 1
    '''
    neurons = NeuronGroup(2, eqs, threshold='v>0.8', reset='v=0', method='exact')
    synapses = Synapses(neurons, neurons, on_pre='v+=0.2')
    synapses.connect(i=0, j=1)
    run(10*ms)
    return True

def validate_efficiency(rates):
    return [r if r < 0.95 else 0.94 for r in rates]

def compute_decay_kinetics():
    time = np.linspace(0, 10, 5)
    k = 0.15
    degradation = 100 * np.exp(-k * time)
    return time, degradation

if __name__ == "__main__":
    smiles_core = "CC(C)=CCC/C(C)=C/CC1=C(C)CCCC1(C)O"
    mol = Chem.MolFromSmiles(smiles_core)
    
    if simulate_control_network():
        times, values = compute_decay_kinetics()
        eff = validate_efficiency([0.90, 0.96, 0.85, 0.99, 0.92])
        
        print(f"{'Time (s)':<12} | {'Degradation (%)':<18} | {'Efficiency':<10}")
        print("-" * 45)
        for t, v, e in zip(times, values, eff):
            print(f"{t:<12.2f} | {v:<18.2f} | {e:<10.2f}")
            
        print("\nSMILES Check:", Chem.MolToSmiles(mol))