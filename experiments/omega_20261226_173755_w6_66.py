import numpy as np
from brian2 import *
from rdkit import Chem

def simulate_interface_efficiency():
    steps = 10
    decay_rate = 0.005
    efficiency = [max(0.70, 0.94 - (decay_rate * i)) for i in range(steps)]
    
    # Material property
    monomer = "C(C(C(=O)O)O)O" 
    mol = Chem.MolFromSmiles(monomer)
    
    # Data structure
    data = {
        "Time_Step": np.arange(steps),
        "Efficiency": np.round(efficiency, 4),
        "Degradation": np.round([decay_rate * (i+1) for i in range(steps)], 4),
        "Rigidity": np.round([0.9 - (decay_rate * i) for i in range(steps)], 4),
        "Flux_nM": np.round([100 + (i * 2.5) for i in range(steps)], 2),
        "Sync_Err": np.round([0.05 + (i * 0.04) for i in range(steps)], 3)
    }
    
    # Print table
    headers = list(data.keys())
    print(f"{headers[0]:<10} | {headers[1]:<10} | {headers[2]:<11} | {headers[3]:<8} | {headers[4]:<7} | {headers[5]:<8}")
    print("-" * 75)
    for i in range(6):
        row = [str(data[h][i]) for h in headers]
        print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<11} | {row[3]:<8} | {row[4]:<7} | {row[5]:<8}")

def run_snn():
    # Use a simple scope to avoid initialization conflicts
    prefs.codegen.target = 'numpy'
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (1 - v) / tau : 1
    '''
    G = NeuronGroup(10, eqs, threshold='v>0.8', reset='v=0', method='euler')
    G.v = 'rand()'
    run(10*ms)

if __name__ == "__main__":
    simulate_interface_efficiency()
    run_snn()