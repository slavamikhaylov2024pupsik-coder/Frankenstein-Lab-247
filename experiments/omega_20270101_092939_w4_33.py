import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

def run_simulation():
    # Energy parameters
    v_in = 5.0
    i_stim = np.linspace(0.01, 0.06, 6)
    efficiency_factor = 0.85
    
    # Molecular weight calculation
    mol = Chem.MolFromSmiles("CC(N)C(=O)NC(C)C(=O)O")
    mw = Descriptors.MolWt(mol)
    
    # Data collection
    data_table = []
    for i in i_stim:
        e_in = i * v_in
        e_out = e_in * efficiency_factor
        heat_loss = e_in - e_out
        
        # Energy conservation check
        if e_out > e_in:
            raise ValueError("Energy conservation violated")
            
        data_table.append([i, e_in, e_out, heat_loss, mw])

    # Print header
    print(f"{'I_in(A)':<10} | {'E_in(W)':<10} | {'E_out(W)':<10} | {'Heat(W)':<10} | {'MolWt'}")
    print("-" * 65)
    
    # Print 6 rows of data
    for row in data_table:
        print(f"{row[0]:.3f}      | {row[1]:.3f}      | {row[2]:.3f}      | {row[3]:.3f}      | {row[4]:.2f}")

    # Brian2 Spiking Simulation
    b2.start_scope()
    tau_val = 10 * b2.ms
    eqs = '''
    dv/dt = (I_val - v) / tau_val : 1
    I_val : 1
    '''
    group = b2.NeuronGroup(1, eqs, threshold='v > 0.5', reset='v = 0', method='euler')
    group.I_val = 2.0
    
    # Run simulation for 50ms
    b2.run(50 * b2.ms)
    
    # Final verification
    assert efficiency_factor < 0.95, "Efficiency exceeds threshold"
    print("\nSimulation process finished.")

if __name__ == "__main__":
    run_simulation()