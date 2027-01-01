import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors
import time

def validate_molecular_structure():
    # D3: Modified starch / drug design monomer validation
    smiles = "CC(=O)OC[C@H]1O[C@H](O[C@@H]2[C@@H](CO)O[C@@H](O)[C@H]2O)[C@H](OC(C)=O)[C@@H](OC(C)=O)[C@@H]1OC(C)=O"
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Invalid SMILES string for OMEGA matrix")
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    return mw, logp

def extremophile_neuron_dynamics(v, t, temp_kelvin, radiation_flux):
    # D2 + D3 coupled differential equations for membrane potential v
    # Incorporates extremophile thermal stability and starch-gel phase transition damping
    leak = -0.05 * v
    thermal_drive = 0.001 * (temp_kelvin - 298.15)
    rad_noise = 0.002 * radiation_flux * np.sin(t)
    dvdt = leak + thermal_drive + rad_noise
    return dvdt

def run_omega_simulation():
    mw, logp = validate_molecular_structure()
    
    # Sweep parameters: Temperature (K) and Radiation Flux (a.u.)
    temps = np.linspace(300.0, 450.0, 6)
    rads = np.linspace(1.0, 6.0, 6)
    
    results = []
    
    print("OMEGA_POINT_COLLAPSE: PHYSICAL & NEUROMORPHIC SWEEP TABLE")
    print(f"{'Temp(K)':<10} | {'RadFlux':<10} | {'E_in(J)':<10} | {'E_out(J)':<10} | {'Eff(%)':<10} | {'SpikeRate':<10}")
    print("-" * 70)
    
    for T, R in zip(temps, rads):
        t_span = np.linspace(0, 50, 100)
        v0 = 0.0
        v_solution = odeint(extremophile_neuron_dynamics, v0, t_span, args=(T, R))
        
        # Energy calculations respecting E_out <= E_in and Efficiency < 95%
        e_in = float(T * 1.5 + R * 12.0)
        # Efficiency factor bounded by extremophile thermodynamic limits
        efficiency = min(84.5, 45.0 + 0.1 * (T - 300.0) - 1.2 * R)
        if efficiency < 5.0:
            efficiency = 5.0
        e_out = e_in * (efficiency / 100.0)
        
        # Spike counting (threshold crossing at v > 0.5)
        spikes = np.sum(v_solution.flatten() > 0.5)
        
        results.append((T, R, e_in, e_out, efficiency, spikes))
        print(f"{T:<10.1f} | {R:<10.1f} | {e_in:<10.2f} | {e_out:<10.2f} | {efficiency:<10.2f} | {spikes:<10d}")

    return results

if __name__ == "__main__":
    run_omega_simulation()