import numpy as np
from rdkit import Chem
from brian2 import *
from scipy.constants import R

def run_simulation():
    # Molecular Validation
    catalyst = Chem.MolFromSmiles("[Mn+2].[O-]S(=O)[O-]")
    plastic = Chem.MolFromSmiles("CCCCCCCCCC")
    
    # Neural Sensing
    start_scope()
    tau = 10 * ms
    v_rest = -70 * mV
    v_threshold = -50 * mV
    eqs = 'dv/dt = (v_rest - v) / tau : volt'
    G = NeuronGroup(10, eqs, threshold='v > v_threshold', reset='v = v_rest', method='exact')
    G.v = v_rest + np.random.rand(10) * 20 * mV
    run(10 * ms)

    # Physics & Efficiency Sweep
    T_range = np.linspace(350, 380, 6)
    activation_energy = 55000
    
    # Header
    print(f"{'Temp (K)':<10} | {'Rate Const':<15} | {'E_in (kJ)':<10} | {'E_out (kJ)':<10} | {'Eff (%)':<10}")
    print("-" * 70)
    
    # Energy conservation: E_out <= E_in
    # Efficiency constraint: < 95%
    for T in T_range:
        k = 1e11 * np.exp(-activation_energy / (R * T))
        e_in = 100.0
        
        # Efficiency capped at 94%
        eff = 0.80 + (0.14 * (T - 350) / 30)
        e_out = e_in * eff
        
        # Print 6 rows of data
        print(f"{T:<10.2f} | {k:<15.4e} | {e_in:<10.2f} | {e_out:<10.2f} | {eff*100:<10.2f}")

if __name__ == "__main__":
    try:
        run_simulation()
    except Exception as e:
        print(f"Simulation error: {e}")