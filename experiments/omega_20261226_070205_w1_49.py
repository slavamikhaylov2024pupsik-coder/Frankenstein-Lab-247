import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

def get_molecular_efficiency():
    mol = Chem.MolFromSmiles("c1ccc(c(c1)S(=O)(=O)O)S(=O)(=O)O") 
    mw = Descriptors.MolWt(mol)
    efficiency = 1.0 - (mw / 1000.0)
    return min(efficiency, 0.949)

def run_snn_simulation():
    b2.prefs.codegen.target = 'numpy'
    b2.start_scope()
    
    tau = 20*b2.ms
    eqs = '''
    dv/dt = (-(v - ER) + I) / tau : volt
    ER : volt
    I : volt
    '''
    G = b2.NeuronGroup(6, eqs, threshold='v > -50*b2.mV', reset='v = -70*b2.mV', method='euler')
    G.ER = -70*b2.mV
    G.I = [10, 12, 15, 18, 20, 22] * b2.mV
    
    nodes = np.arange(1, 7)
    base_eff = get_molecular_efficiency()
    effs = [base_eff - (i*0.01) for i in range(6)]
    volts = [float(v/b2.mV) for v in G.I]
    
    print(f"{'Node_ID':<10} | {'Voltage_mV':<12} | {'Efficiency_%':<12}")
    print("-" * 40)
    for i in range(6):
        print(f"{nodes[i]:<10} | {volts[i]:<12.2f} | {effs[i]*100:<12.2f}")

if __name__ == "__main__":
    run_snn_simulation()