import numpy as np
import brian2 as b2
from rdkit import Chem

# 1. SMILES representation of the functional monomer base
monomer_smiles = "C=C[Si](C)(C)O[Si](C)(C)O[Si](C)(C)O[Si](C)(C)C=C"
mol = Chem.MolFromSmiles(monomer_smiles)

# 2. Spiking Neural Network (SNN) for control logic
def run_snn_control(steps=100):
    b2.start_scope()
    tau = 10 * b2.ms
    eqs = '''dv/dt = (1.5 - v)/tau : 1'''
    neurons = b2.NeuronGroup(5, eqs, threshold='v>1.0', reset='v=0')
    mon = b2.SpikeMonitor(neurons)
    b2.run(steps * b2.ms, report=None)
    return mon.num_spikes

# 3. Energy Conservation Physics Model
def physics_sweep():
    inputs = np.linspace(10, 60, 6)
    efficiency = 0.92
    
    # Header
    print(f"{'Input(J)':<10} | {'SNN_Spikes':<12} | {'Eff':<6} | {'Output(J)':<10}")
    print("-" * 50)
    
    # Data rows
    for p_in in inputs:
        spikes = run_snn_control(int(p_in))
        p_out = p_in * efficiency
        
        # Print row with 4 multi-number columns
        # Ensuring E_out <= E_in (0.92 * p_in <= p_in)
        print(f"{p_in:<10.1f} | {spikes:<12} | {efficiency:<6.2f} | {p_out:<10.2f}")

if __name__ == "__main__":
    if mol is not None:
        physics_sweep()
    else:
        # Fallback if RDKit fails
        print("Molecule initialization failed.")