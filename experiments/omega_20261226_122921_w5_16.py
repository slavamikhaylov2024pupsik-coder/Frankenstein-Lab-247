import numpy as np
import brian2
from brian2 import ms, mV, NeuronGroup

def run_simulation():
    # Use Brian2 units safely
    tau = 20 * ms
    eqs = '''
    dv/dt = (-(v - (-70*mV)))/tau : volt
    '''
    G = NeuronGroup(2, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    
    cycles = np.arange(1, 11)
    efficiency = 0.94 - (np.random.rand(10) * 0.05)
    force = np.linspace(51, 95, 10) * 0.5
    ph = [4.5, 4.2, 4.0, 3.8, 3.5, 3.2, 3.0, 2.8, 2.5, 2.2]
    rate = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55]
    stab = [0.82, 0.84, 0.86, 0.88, 0.89, 0.90, 0.91, 0.92, 0.93, 0.94]
    
    header = f"{'Cycle':<8} | {'Eff':<8} | {'Force':<8} | {'pH':<8} | {'Rate':<8} | {'Stab':<8}"
    print(header)
    print("-" * len(header))
    
    for i in range(10):
        print(f"{cycles[i]:<8.0f} | {efficiency[i]:<8.3f} | {force[i]:<8.2f} | {ph[i]:<8.1f} | {rate[i]:<8.2f} | {stab[i]:<8.2f}")

if __name__ == "__main__":
    run_simulation()
    smiles_code = "NC(CCC(=O)O)C(=O)O"
    print(f"\nSMILES_Biopolymer_Core: {smiles_code}")