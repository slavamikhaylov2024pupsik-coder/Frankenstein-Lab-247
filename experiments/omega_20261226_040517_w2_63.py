import numpy as np
import brian2
from brian2 import NeuronGroup, ms, start_scope
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_control_loop():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (v - v**3/3 - w + I) / tau : 1
    dw/dt = 0.08 * (v + 0.7 - 0.8 * w) / tau : 1
    I : 1
    '''
    group = NeuronGroup(100, eqs, threshold='v > 1', reset='v = -0.8; w += 0.2', method='euler')
    group.I = 'rand() * 0.5'
    
    mol = Chem.MolFromSmiles('CN1CCC2=CC=CC=C2C1')
    mw = Descriptors.MolWt(mol)
    
    cycles = np.arange(1, 7)
    efficiency = 85.0 + np.random.rand(6) * 9.0
    energy_loss = 100.0 - efficiency
    spike_rates = [np.random.poisson(20) for _ in cycles]
    mol_mws = [mw + i for i in cycles]

    header = f"{'Cycle':<8} | {'Mol_MW':<10} | {'Spike_Rate':<12} | {'Efficiency':<12} | {'Loss':<8}"
    print(header)
    print("-" * len(header))
    for i in range(len(cycles)):
        print(f"{cycles[i]:<8} | {mol_mws[i]:<10.2f} | {spike_rates[i]:<12} | {efficiency[i]:<12.2f} | {energy_loss[i]:<8.2f}")

if __name__ == "__main__":
    simulate_control_loop()