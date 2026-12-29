import numpy as np
from brian2 import *
from rdkit import Chem

# Simulation of NMTI Synaptic Plasticity under Energy Constraints
def simulate_nmti_system():
    # Constants
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    
    # Sweep parameters for efficiency and energy
    input_currents = np.linspace(0.1, 1.0, 6)
    results = []
    
    for I_val in input_currents:
        # Energy Constraint: E_out <= E_in * 0.95 (Efficiency < 95%)
        E_in = I_val**2
        E_out = E_in * 0.92
        
        # Spike generation as a proxy for signal propagation in metal-mesh
        G = NeuronGroup(10, eqs, threshold='v>0.8', reset='v=0', method='euler')
        G.I = I_val
        
        # Calculate signal integrity based on spike frequency
        mon = SpikeMonitor(G)
        run(50*ms)
        
        integrity = len(mon.t) / 500.0
        eff = E_out / E_in
        status = "ACTIVE" if eff < 0.95 else "EXCEEDED"
        results.append([I_val, E_in, E_out, integrity, eff, status])
    
    # Print formatted table without using pandas
    headers = ["Input_I", "E_In", "E_Out", "Integrity", "Efficiency", "Status"]
    print(f"{headers[0]:<10} {headers[1]:<10} {headers[2]:<10} {headers[3]:<10} {headers[4]:<12} {headers[5]:<10}")
    print("-" * 66)
    for row in results:
        print(f"{row[0]:<10.2f} {row[1]:<10.4f} {row[2]:<10.4f} {row[3]:<10.4f} {row[4]:<12.4f} {row[5]:<10}")

# Chemical structure for the resistive lattice molecule
# Representing a Ferrocene-based conductive polymer chain
mol = Chem.MolFromSmiles('C1=CC=CC=C1[Fe]23(C4=CC=CC=C4)(C5=CC=CC=C5)C6=CC=CC=C6')
print(f"\nSMILES Representation: {Chem.MolToSmiles(mol)}")

if __name__ == "__main__":
    simulate_nmti_system()