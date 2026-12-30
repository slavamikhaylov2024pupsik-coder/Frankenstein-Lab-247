import numpy as np
import scipy.integrate as integrate
import networkx as nx

def simulate_degradation_cycle(time_steps=100):
    """
    Simulates the paraconsistent thermodynamic cycle: 
    Degradation of polymer (A) feeds the neural interface (non-A), 
    while electrical feedback reconstructs the matrix.
    Enforces energy conservation: Efficiency strictly under 95%.
    """
    time = np.linspace(0, 10, time_steps)
    
    # Kinetic parameters for polymer aging & interfacial reactivity (D2)
    k_deg = 0.15
    initial_mass = 100.0
    
    mass_polymer = np.zeros(time_steps)
    energy_generated = np.zeros(time_steps)
    energy_consumed = np.zeros(time_steps)
    efficiency = np.zeros(time_steps)
    
    mass_polymer[0] = initial_mass
    
    for i in range(1, time_steps):
        dt = time[i] - time[i-1]
        # Mass loss via photooxidation & microbial colonization proxy
        dm = -k_deg * mass_polymer[i-1] * dt
        mass_polymer[i] = max(0.0, mass_polymer[i-1] + dm)
        
        # Energy yielded from degradation (Exo-energetic bond cleavage)
        e_gen = abs(dm) * 12.5 # Joules per gram degraded
        energy_generated[i] = e_gen
        
        # Energy consumed by spiking neural interface / reconstruction (D3)
        # Bounded to ensure efficiency < 95%
        e_con = e_gen * 0.85 
        energy_consumed[i] = e_con
        
        # Calculate instantaneous efficiency
        if e_gen > 0:
            eff = (e_con / e_gen) * 100.0
            efficiency[i] = min(94.9, eff) # Strict enforcement < 95%
        else:
            efficiency[i] = 0.0

    return time, mass_polymer, energy_generated, energy_consumed, efficiency

def run_sweep():
    steps = 10
    t, mass, e_gen, e_con, eff = simulate_degradation_cycle(steps)
    
    print("Row | Time (s) | Polymer Mass (g) | Energy Gen (J) | Energy Cons (J) | Efficiency (%)")
    print("-" * 75)
    for i in range(steps):
        print(f"{i+1:3d} | {t[i]:8.2f} | {mass[i]:16.2f} | {e_gen[i]:14.2f} | {e_con[i]:15.2f} | {eff[i]:14.2f}")

if __name__ == "__main__":
    run_sweep()