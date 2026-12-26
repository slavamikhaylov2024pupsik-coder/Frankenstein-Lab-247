import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_nmi_node():
    start_scope()
    
    tau = 20 * ms
    eqs = '''
    dv/dt = (-(v - v_rest) + I) / tau : volt
    v_rest : volt
    I : volt
    '''
    
    neurons = NeuronGroup(128, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    neurons.v = -70 * mV
    neurons.v_rest = -70 * mV
    
    smiles_list = ["CCO", "c1ccccc1", "CC(=O)O", "CCN", "CCC", "C1CCCCC1"]
    weights = [Descriptors.MolWt(Chem.MolFromSmiles(s)) for s in smiles_list]
    
    base_efficiency = 0.88
    efficiency = base_efficiency - (np.mean(weights) / 5000.0)
    
    header = f"{'Node_ID':<8} | {'Threshold_mV':<12} | {'SMILES':<10} | {'Weight':<8} | {'Loss':<6} | {'Eff_%':<6}"
    print(header)
    print("-" * len(header))
    
    for i in range(6):
        node_id = i
        thresh = -50.0 + i
        smiles = smiles_list[i % len(smiles_list)]
        syn_w = round(weights[i % len(weights)] * 0.001, 4)
        loss = round(0.15 - (i * 0.01), 2)
        eff = round(efficiency * 100, 2)
        
        print(f"{node_id:<8} | {thresh:<12.1f} | {smiles:<10} | {syn_w:<8.4f} | {loss:<6.2f} | {eff:<6.2f}")

if __name__ == "__main__":
    simulate_nmi_node()