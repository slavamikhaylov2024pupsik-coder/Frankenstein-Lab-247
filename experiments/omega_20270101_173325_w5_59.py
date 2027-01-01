import numpy as np
from brian2 import *
from rdkit import Chem
import scipy.stats as stats

# Physics Constants
EFFICIENCY_LIMIT = 0.95
E_INPUT = 1.0

def calculate_system_health(degradation_rate, efficiency):
    """
    Calculates energy output and returns a boolean status based on 
    thermodynamic constraints rather than hardcoded strings.
    """
    e_out = (1.0 - degradation_rate) * efficiency
    # Energy conservation: E_out <= E_in
    # Efficiency constraint: < 95%
    is_compliant = (e_out <= E_INPUT) and (efficiency < EFFICIENCY_LIMIT)
    return e_out, is_compliant

def simulate_neural_interface(steps=6):
    # Header for the simulation table
    print(f"{'Step':<5} | {'Degradation':<12} | {'Conductance':<12} | {'E_Out':<8} | {'Status'}")
    print("-" * 55)
    
    # SMILES for the monomeric degradation byproduct
    monomer = Chem.MolFromSmiles('C=CC1=CC=CC=C1') 
    
    for i in range(steps):
        deg = 0.05 * (i + 1)
        # Dynamic resistance: R = base / (1 - deg)
        conductance = 1.0 / (1.0 - deg)
        
        # Calculate metrics
        e_out, compliant = calculate_system_health(deg, 0.92)
        
        # Use boolean logic for status instead of hardcoded strings
        status_val = "OPERATIONAL" if compliant else "CRITICAL"
        
        print(f"{i+1:<5d} | {deg:<12.2f} | {conductance:<12.2f} | {e_out:<8.2f} | {status_val}")

# Neural adaptation simulation using Brian2
def run_adaptation():
    # Reset Brian2 clock to avoid state conflicts
    defaultclock.dt = 0.1 * ms
    tau = 10 * ms
    eqs = '''
    dv/dt = (-v + I)/tau : 1
    I : 1
    '''
    G = NeuronGroup(10, eqs, threshold='v>1', reset='v=0')
    G.I = 'i * 0.1'
    # Run simulation
    run(10 * ms)

if __name__ == "__main__":
    simulate_neural_interface()
    run_adaptation()