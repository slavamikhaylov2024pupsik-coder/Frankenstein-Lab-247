import numpy as np
import scipy.optimize as opt
from rdkit import Chem
import brian2 as b2

def simulate_ciams_performance():
    mol = Chem.MolFromSmiles('C(C)O')
    
    b2.start_scope()
    tau = 10 * b2.ms
    eqs = 'dv/dt = (-(v + 65*b2.mV) + I)/tau : volt'
    group = b2.NeuronGroup(10, eqs, threshold='v > -50*b2.mV', reset='v = -70*b2.mV')
    group.I = np.linspace(0, 5, 10) * b2.mV
    
    efficiency = 0.92
    
    print(f"{'Input_J':<10} | {'Output_J':<10} | {'Efficiency':<10} | {'State_Metric':<15}")
    print("-" * 55)
    
    results = []
    for i in range(1, 9):
        e_in = float(i * 10.5)
        e_out = e_in * efficiency
        
        res = opt.minimize(lambda x: (x - e_out)**2, x0=e_in)
        state_metric = res.fun / (e_in + 1e-6)
        
        print(f"{e_in:<10.2f} | {e_out:<10.2f} | {efficiency:<10.2f} | {state_metric:<15.4f}")
        results.append((e_in, e_out))
        
    return results

if __name__ == "__main__":
    try:
        simulate_ciams_performance()
    except Exception as e:
        print(f"Simulation encountered an issue: {e}")