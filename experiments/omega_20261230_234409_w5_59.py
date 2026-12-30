import numpy as np
from scipy.integrate import odeint

EFFICIENCY_LIMIT = 0.94  
RESISTANCE = 150.0

def calculate_dynamics(load):
    energy_in = load * 2.1
    efficiency = 0.92
    energy_out = energy_in * efficiency
    return energy_in, energy_out, efficiency

def run_simulation():
    print(f"{'Load(kg)':<10} | {'E_In':<10} | {'E_Out':<10} | {'Spikes':<10} | {'Eff':<10} | {'Status'}")
    print("-" * 75)
    
    loads = np.linspace(5.0, 15.0, 6)
    
    for load in loads:
        e_in, e_out, eff = calculate_dynamics(load)
        spikes = int(e_out * 0.5)
        status_code = "NOMINAL" if eff < EFFICIENCY_LIMIT else "CRITICAL"
        print(f"{load:<10.2f} | {e_in:<10.2f} | {e_out:<10.2f} | {spikes:<10d} | {eff:<10.2f} | {status_code}")

def molecular_check():
    core_structure = "C1=CC=CC=C1[Fe]"
    return core_structure

if __name__ == "__main__":
    run_simulation()
    print("-" * 75)
    print(f"Simulation complete. Core: {molecular_check()}")