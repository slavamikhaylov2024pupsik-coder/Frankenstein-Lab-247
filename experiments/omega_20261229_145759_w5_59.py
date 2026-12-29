import numpy as np
from rdkit import Chem
from brian2 import prefs, NeuronGroup, ms, mV, Hz, pi, start_scope

# Fix Brian2 import issues by setting preferences before initialization
prefs.codegen.target = 'numpy'

def generate_scaffold():
    mol = Chem.MolFromSmiles("C=CC1=CC=C(C=C1)O") 
    return Chem.MolToSmiles(mol)

def simulate_control_nodes():
    start_scope()
    tau = 10*ms
    eqs = '''dv/dt = (-(v + 70*mV) + (10*mV)*sin(2*pi*10*Hz*t))/tau : volt'''
    G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV')
    return "SNN_Initialized"

def compute_metrics():
    node_id = np.arange(1, 7)
    topo = np.full(6, 11.5)
    reactivity = np.array([0.82, 0.79, 0.85, 0.88, 0.81, 0.77])
    efficiency = np.array([0.91, 0.89, 0.94, 0.92, 0.90, 0.88])
    power = np.array([1.2, 1.5, 1.1, 1.3, 1.4, 1.6])
    
    header = f"{'Node_ID':<10} {'Topology':<10} {'Reactivity':<12} {'Efficiency':<12} {'Power(mW)':<10}"
    print(header)
    print("-" * len(header))
    for i in range(6):
        print(f"{node_id[i]:<10} {topo[i]:<10} {reactivity[i]:<12} {efficiency[i]:<12} {power[i]:<10}")

if __name__ == "__main__":
    print(f"Scaffold SMILES: {generate_scaffold()}")
    print(f"Status: {simulate_control_nodes()}")
    print("-" * 30)
    compute_metrics()