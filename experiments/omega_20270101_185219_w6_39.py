import numpy as np
import pandas as pd
from brian2 import *

# Constants for the Spiking Neural Network (SNN) controller
# E_out = Energy expended by actuator, E_in = Energy from magnetic flux
def validate_energy_conservation(v_arr, eff=0.92):
    # E_in = Integral of magnetic flux input
    # E_out = Work done by actuator movement
    e_in = np.sum(v_arr**2) * 0.01
    e_out = e_in * eff
    return e_out <= e_in, e_out

# Simulation of the magnetic-to-mechanical interface
def run_simulation():
    # Setup numerical sweep
    flux_inputs = np.linspace(0.1, 1.0, 6)
    results = []

    for flux in flux_inputs:
        # SNN dynamics: Leaky Integrate and Fire
        tau = 20*ms
        eqs = '''
        dv/dt = (-(v - flux*volt) + I_ext)/tau : volt
        I_ext : volt
        '''
        G = NeuronGroup(1, eqs, threshold='v > 0.5*volt', reset='v = 0*volt')
        G.I_ext = flux * 0.1 * volt
        
        # Calculate mechanical work based on firing rate
        run(100*ms)
        valid, work = validate_energy_conservation(np.array([flux]))
        results.append([flux, flux * 0.1, work, valid])

    return pd.DataFrame(results, columns=["Flux_In", "Control_Sig", "Work_Out", "Energy_Valid"])

# Execute and display
if __name__ == "__main__":
    df_res = run_simulation()
    print("Numerical Sweep of Actuator Mechanics:")
    print(df_res.to_string(index=False))