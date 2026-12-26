import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_ncss_architecture():
    # Force standard numpy target to avoid complex C++ compilation issues in restricted environments
    b2.prefs.codegen.target = 'numpy'
    
    mol = Chem.MolFromSmiles('CCN(CC)CC')
    mw = Descriptors.MolWt(mol)
    
    b2.start_scope()
    tau = 10*b2.ms
    eqs = '''
    dv/dt = (-(v - v_rest) + I) / tau : 1
    v_rest : 1
    I : 1
    '''
    group = b2.NeuronGroup(6, eqs, threshold='v > 1.0', reset='v = 0', method='euler')
    group.v_rest = mw / 200.0
    group.I = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    
    mon = b2.SpikeMonitor(group)
    b2.run(100*b2.ms)
    
    print(f"{'Neuron_ID':<10} | {'Input_Current':<15} | {'Spike_Count':<12} | {'Efficiency_%':<12}")
    print("-" * 60)
    for i in range(6):
        count = int(mon.count[i])
        # Efficiency capped below 95% as requested
        efficiency = min(94.9, (count / 15.0) * 90.0)
        print(f"{i:<10} | {group.I[i]:<15.2f} | {count:<12} | {efficiency:<12.2f}")

if __name__ == "__main__":
    simulate_ncss_architecture()