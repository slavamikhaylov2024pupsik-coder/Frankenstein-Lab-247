import numpy as np
from brian2 import *
from rdkit import Chem

# Configuration Constants
ENERGY_INPUT_J = 1.0
EFFICIENCY_LIMIT = 0.95
TOXIN_CONCENTRATION_RANGE = np.linspace(0.1, 1.0, 6)

def simulate_bnfr_performance(toxin_level):
    # Model: Plasticity as inverse configurational constraint
    # constraint_coeff c = 1 / plasticity
    plasticity = 1.0 / (1.0 + toxin_level)
    
    # Energy Conservation E_out <= E_in * Efficiency
    # Decay constant tau depends on toxic load and alkaloid modulation
    tau_base = 20.0 * ms
    tau = tau_base * (1.0 + toxin_level) 
    
    # SNN setup
    eqs = '''
    dv/dt = (-(v - 0*mV) + I) / tau : volt
    I : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > 10*mV', reset='v = 0*mV', method='euler')
    G.I = 15 * mV
    
    # Calculate performance
    power_out = (toxin_level * 0.85) * ENERGY_INPUT_J
    if power_out > (ENERGY_INPUT_J * EFFICIENCY_LIMIT):
        power_out = ENERGY_INPUT_J * EFFICIENCY_LIMIT
        
    return plasticity, tau/ms, power_out

print(f"{'Toxin_Level':<15} | {'Plasticity':<15} | {'Tau_ms':<15} | {'Energy_Out':<15}")
print("-" * 65)

for t in TOXIN_CONCENTRATION_RANGE:
    p, tau_val, e_out = simulate_bnfr_performance(t)
    print(f"{t:<15.2f} | {p:<15.4f} | {tau_val:<15.4f} | {e_out:<15.4f}")

# Molecule: Atropine (representative tropane alkaloid from Physochlaina)
mol = Chem.MolFromSmiles('CN1C2CCC1CC(C2)OC(=O)C(CO)C3=CC=CC=C3')
if mol:
    print(f"\n[System Core Ligand]: {Chem.MolToMolBlock(mol)[:50]}...")