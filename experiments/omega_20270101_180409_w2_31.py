import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.signal import savgol_filter

# SMILES for Ion-Conductive Polymer Additive: Poly(ethylene glycol) diacrylate derivative
smiles_struct = "O=C(OCC(C)O)C=C" 
mol = Chem.MolFromSmiles(smiles_struct)
mw = Descriptors.MolWt(mol)

def simulate_system(n_steps=10):
    # Brian2 Spiking Neuron Setup for EMG integration
    tau = 10*b2.ms
    eqs = '''
    dv/dt = (-(v-v_rest) + I_ext)/tau : volt
    I_ext : volt
    v_rest : volt
    '''
    G = b2.NeuronGroup(1, eqs, threshold='v > 10*b2.mV', reset='v = 0*b2.mV', method='exact')
    G.v = 0*b2.mV
    G.v_rest = 0*b2.mV
    
    results = []
    e_in = 100.0
    
    print("Step | EMG_Input | SOC_State | Energy_Out | Efficiency")
    print("-" * 55)
    
    for i in range(n_steps):
        emg_signal = np.random.uniform(0.1, 0.5)
        G.I_ext = emg_signal * b2.mV
        b2.run(10*b2.ms)
        
        # Energy Conservation: Efficiency < 0.95
        soc = 1.0 - (i * 0.08)
        energy_out = (emg_signal * soc * 0.94) * e_in
        efficiency = energy_out / (e_in * (emg_signal + 0.1))
        
        results.append([i, emg_signal, soc, energy_out, min(efficiency, 0.94)])
        print(f"{i:4d} | {emg_signal:.4f}    | {soc:.4f}    | {energy_out:.4f}     | {min(efficiency, 0.94):.4f}")
    
    return results

if __name__ == "__main__":
    simulate_system()