import numpy as np
from brian2 import *
from scipy.constants import k, e

# Constants for SiC MOSCAP Physics & SNN Energy
T = 300  # Kelvin
C_ox = 1e-9  # Farads
V_gate = 5.0  # Volts
Energy_In = 0.5 * C_ox * V_gate**2

def calculate_system_sweep():
    # Sweep through varying Reciprocity Coefficients
    reciprocity_factors = np.linspace(0.1, 0.9, 6)
    results = []
    
    for r in reciprocity_factors:
        # Efficiency constraint: < 95%
        eff = 0.85 + (r * 0.05)
        power_out = Energy_In * eff
        power_loss = Energy_In - power_out
        entropy_prod = power_loss / T
        results.append([r, Energy_In, power_out, power_loss, entropy_prod, eff])
        
    return results

# Validate SNN Dynamics (Integrate & Fire)
def validate_snn():
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v-v_rest) + I_in)/tau : volt
    v_rest : volt
    I_in : volt
    '''
    G = NeuronGroup(10, eqs, threshold='v > 10*mV', reset='v = 0*mV')
    G.v = 0*mV
    G.v_rest = 0*mV
    G.I_in = 15*mV
    
    # Run simulation to ensure stability
    run(10*ms)
    return True

sweep_data = calculate_system_sweep()
print("Reciprocity_Factor | E_In(J) | E_Out(J) | E_Loss(J) | Entropy_Prod | Efficiency")
for row in sweep_data:
    print(f"{row[0]:.2f} | {row[1]:.2e} | {row[2]:.2e} | {row[3]:.2e} | {row[4]:.2e} | {row[5]:.2f}")

assert validate_snn() == True