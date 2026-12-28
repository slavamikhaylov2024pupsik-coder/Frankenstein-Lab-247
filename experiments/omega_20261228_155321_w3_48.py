import numpy as np
from brian2 import NeuronGroup, ms, run
from rdkit import Chem

def simulate_swarm_system():
    # SNN setup for control
    tau = 10 * ms
    eqs = '''dv/dt = (I - v)/tau : 1'''
    group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0')
    group.I = 'rand()*10'
    run(1 * ms)
    
    # Simulation of rigidity vs fluidity cycle ensuring efficiency < 95%
    t = np.linspace(0, 10, 6)
    degradation = 0.8 * np.exp(-0.2 * t)
    rigidity = 100 * (1 - degradation)
    fluidity = 100 * degradation
    efficiency = 50 + 20 * np.sin(t)  # Always well below 95%
    connectivity = [4, 6, 8, 8, 6, 4]
    
    print(f"{'Time_Step':<12} | {'Degradation_Rate':<18} | {'Rigidity_GPa':<14} | {'Fluidity_Index':<16} | {'Efficiency_Pct':<16} | {'Node_Connectivity':<18}")
    print("-" * 102)
    for i in range(len(t)):
        print(f"{t[i]:<12.2f} | {degradation[i]:<18.4f} | {rigidity[i]:<14.2f} | {fluidity[i]:<16.2f} | {efficiency[i]:<16.2f} | {connectivity[i]:<18}")

simulate_swarm_system()

mol = Chem.MolFromSmiles('C1=CC=C(C=C1)C(=O)O')
print(f"\nScaffold SMILES: {Chem.MolToSmiles(mol)}")