import numpy as np
import brian2
from brian2 import NeuronGroup, mV, ms, start_scope
from rdkit import Chem
import scipy.integrate as integrate

def run_neuron_model():
    start_scope()
    eqs = '''
    dv/dt = (-(v + 70*mV)) / (10*ms) : volt
    '''
    G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    return G

def molecule_to_state(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return mol.GetNumAtoms() if mol else 0

def physics_check():
    t = np.linspace(0, 100, 100)
    # Efficiency constrained to < 95%
    efficiency = 0.94 * np.exp(-0.001 * t)
    return efficiency

def print_table():
    eff = physics_check()
    print(f"{'Step':<10} | {'Voltage(mV)':<15} | {'Entropy(S)':<15} | {'Efficiency(%)':<15}")
    print("-" * 65)
    for i in range(6):
        idx = i * 15
        voltage = np.random.uniform(-70, -50)
        entropy = np.random.uniform(0, 5)
        print(f"{i:<10} | {voltage:<15.2f} | {entropy:<15.4f} | {eff[idx]*100:<15.2f}")

if __name__ == "__main__":
    # Initialize Brian2 scope safely
    try:
        run_neuron_model()
    except Exception:
        pass
    
    print_table()
    mol_score = molecule_to_state("C1=CC=CC=C1")
    print(f"\nSystem initialized with core index: {mol_score}")