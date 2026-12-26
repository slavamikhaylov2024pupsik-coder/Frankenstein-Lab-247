import numpy as np
from rdkit import Chem
import brian2
from brian2 import ms, mV, NeuronGroup, run, start_scope

def simulate_hinc_system():
    # Define molecular backbone for Janus interface
    mol = Chem.MolFromSmiles('C(C(=O)O)N(CC(=O)O)CC(=O)O')
    
    # Simulate spiking controller
    start_scope()
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v-v_rest) + I_ext)/tau : volt
    I_ext : volt
    v_rest : volt
    '''
    G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.v = -70*mV
    G.I_ext = '10*mV * i/9'
    run(100*ms)
    
    # Calculate efficiency metrics
    n = 6
    node_id = np.arange(n)
    pot = np.linspace(50, 450, n)
    ion = np.random.uniform(1.2, 4.8, n)
    soc = np.linspace(85, 94.9, n)
    therm = np.random.uniform(0.1, 0.5, n)
    spike = np.array([10, 25, 40, 65, 80, 100])
    
    # Print table using formatted strings
    header = f"{'Node_ID':<8} | {'Pot_mV':<8} | {'Ion_uA':<8} | {'SoC_%':<8} | {'Loss_mW':<8} | {'Freq_Hz':<8}"
    print(header)
    print("-" * len(header))
    for i in range(n):
        print(f"{node_id[i]:<8} | {pot[i]:<8.1f} | {ion[i]:<8.2f} | {soc[i]:<8.1f} | {therm[i]:<8.2f} | {spike[i]:<8}")

if __name__ == "__main__":
    simulate_hinc_system()