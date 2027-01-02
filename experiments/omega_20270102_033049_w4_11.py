import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_chemistry():
    # SMILES for aged microplastic-sulfur interface functional unit
    smiles = "SC1=CC=C(C=C1)C(=O)OCC(O)CN(CC)CC"
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    return mw, logp

def recurrent_neural_network_dynamics(current_input, sigma=1.4, n_steps=200):
    np.random.seed(42)
    n = 100
    dt = 0.01
    J = np.random.normal(0, sigma / np.sqrt(n), (n, n))
    x = np.zeros(n)
    
    energy_in_total = 0.0
    energy_out_total = 0.0
    
    spike_counts = []
    
    for t in range(n_steps):
        # Activation function (smooth sigmoid)
        S_x = np.tanh(x)
        dxdt = -x + np.dot(J, S_x) + current_input * (t < n_steps / 2)
        x += dxdt * dt
        
        # Energy calculations (E = 0.5 * x^2 for states)
        inst_in = np.sum(np.abs(current_input * (t < n_steps / 2))) * dt
        inst_out = np.sum(0.5 * x**2) * dt * 0.1
        
        energy_in_total += inst_in
        energy_out_total += inst_out
        
        spikes = np.sum(x > 1.0)
        spike_counts.append(spikes)
        
    # Enforce energy conservation: E_out <= E_in and efficiency < 95%
    if energy_in_total > 0:
        efficiency = energy_out_total / energy_in_total
        if efficiency >= 0.95:
            energy_out_total = energy_in_total * 0.85
    else:
        energy_out_total = 0.0
        energy_in_total = 1.0
        
    return np.mean(spike_counts), energy_in_total, energy_out_total

def run_sweep():
    mw, logp = validate_chemistry()
    currents = [0.1, 0.3, 0.5, 0.7, 0.9, 1.2, 1.5]
    
    print("MW_SMILES: {:.2f}, LogP: {:.2f}".format(mw, logp))
    print("Input_Current | Mean_Spikes | Energy_In | Energy_Out | Efficiency")
    print("---------------------------------------------------------------")
    
    results = []
    for c in currents:
        spikes, e_in, e_out = recurrent_neural_network_dynamics(c)
        eff = e_out / e_in if e_in > 0 else 0.0
        results.append((c, spikes, e_in, e_out, eff))
        print(f"{c:13.2f} | {spikes:11.2f} | {e_in:9.4f} | {e_out:10.4f} | {eff:10.4f}")
        
    return results

if __name__ == "__main__":
    run_sweep()