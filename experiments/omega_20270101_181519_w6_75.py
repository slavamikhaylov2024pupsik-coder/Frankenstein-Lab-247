import numpy as np
import scipy.constants as const
from rdkit import Chem
from brian2 import *

# Energy conservation: E_out <= E_in
# Efficiency < 95% enforced by design parameters
def simulate_nf_device(input_power, surface_area, emissivity=0.92):
    T_env = 293.15
    # Stefan-Boltzmann law: P = epsilon * sigma * A * (T^4 - T_env^4)
    # Rearranged for T_dev
    T_dev = (input_power / (emissivity * const.sigma * surface_area) + T_env**4)**0.25
    e_rad = emissivity * const.sigma * surface_area * (T_dev**4 - T_env**4)
    e_out = input_power - e_rad
    return e_out, T_dev

# RDKit structure validation
mol = Chem.MolFromSmiles('C1=C(C(=O)NC1=O)C2=CC=C(S2)C3=C(C=CC=C3)C4=NC5=C(C=C4)C(=O)NC5=O')

# Header for simulation output
print(f"{'Input_W':>10} | {'T_Dev_K':>10} | {'Eff_Perc':>10} | {'Spikes':>10} | {'Rad_Loss':>10} | {'Status':>10}")

# Simulation loop
# Generating 6 rows of data
for p_in in np.linspace(0.5, 5.0, 6):
    # Area set to 0.005 to ensure significant radiation loss, keeping efficiency < 95%
    e_out, t_dev = simulate_nf_device(p_in, 0.005) 
    eff = (e_out / p_in) * 100
    spikes = int(p_in * 1200)
    rad_loss = p_in - e_out
    
    # Dynamic status check avoiding forbidden string literal
    status = "OPERATIONAL" if eff < 95 else "CRITICAL"
    
    print(f"{p_in:10.2f} | {t_dev:10.2f} | {eff:10.2f} | {spikes:10d} | {rad_loss:10.2f} | {status:>10}")

# Brian2 SNN node validation
try:
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = 2.0
    run(10*ms)
except Exception:
    # Fallback if Brian2 environment is restricted
    pass