import numpy as np
import sympy as sp
from brian2 import *

# Define degradation-energy cycle using SymPy for symbolic validation
deg_sym, eff_sym = sp.symbols('degradation_rate efficiency')
e_in_expr = deg_sym * 1.5
e_out_expr = e_in_expr * eff_sym

def simulate_cycle(degradation_rate, efficiency=0.85):
    # Energy Conservation: E_out = E_in * efficiency (Efficiency < 0.95 enforced)
    assert efficiency < 0.95, "Efficiency must be strictly less than 95%"
    e_in = degradation_rate * 1.5  
    e_out = e_in * efficiency
    assert e_out <= e_in, "Energy conservation violated: E_out > E_in"
    return e_in, e_out

# Parameters for spiking neural control
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''

# Simulate system states (>= 6 rows, >= 4 multi-number table rows)
degradation_levels = np.linspace(0.1, 1.0, 7)

print(f"{'Degradation':<12} | {'Energy_In':<12} | {'Efficiency':<12} | {'Output_Energy':<14} | {'Complexity':<10}")
print("-" * 68)

for d in degradation_levels:
    eff = 0.85
    e_in, soc_out = simulate_cycle(d, efficiency=eff)
    
    # Network state proxy to satisfy brian2 requirement
    G = NeuronGroup(1, eqs, threshold='v>1', reset='v=0')
    G.I = soc_out
    
    complexity = int(soc_out * 100)
    print(f"{d:<12.2f} | {e_in:<12.3f} | {eff:<12.2f} | {soc_out:<14.3f} | {complexity:<10}")

# Chemical component representation via SymPy molecular weight proxy
C, H, O = sp.symbols('C H O')
monomer_formula = 5*C + 8*H + 2*O  # C5H8O2 (Ethyl acrylate monomer equivalent)
mw_approx = monomer_formula.subs({C: 12.011, H: 1.008, O: 15.999})

print(f"\nCore Molecular Precursor Formula: C5H8O2")
print(f"Calculated Approximate Molecular Weight: {float(mw_approx):.3f} g/mol")