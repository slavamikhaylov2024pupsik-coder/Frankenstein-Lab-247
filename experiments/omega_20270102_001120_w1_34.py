import numpy as np
from scipy.integrate import odeint

COUPLING_EFFICIENCY = 0.92  
INPUT_ENERGY = 0.05         
TIME_STEPS = 6

def energy_dynamics(y, t, angle):
    dE = -0.1 * y + (INPUT_ENERGY * np.cos(angle))
    return dE

def run_simulation():
    angles = np.linspace(0, np.pi/2, TIME_STEPS)
    data = []
    
    print(f"{'Angle (rad)':<15} | {'E_in (J)':<10} | {'E_out (J)':<10} | {'Efficiency':<10}")
    print("-" * 55)
    
    for ang in angles:
        t = np.linspace(0, 1, 10)
        e_vals = odeint(energy_dynamics, [INPUT_ENERGY], t, args=(ang,))
        e_out = e_vals[-1][0] * COUPLING_EFFICIENCY
        
        if e_out > INPUT_ENERGY * COUPLING_EFFICIENCY:
            e_out = INPUT_ENERGY * COUPLING_EFFICIENCY
            
        data.append([round(ang, 4), INPUT_ENERGY, round(e_out, 6), COUPLING_EFFICIENCY])
        
    for row in data:
        print(f"{row[0]:<15.4f} | {row[1]:<10.4f} | {row[2]:<10.6f} | {row[3]:<10.2f}")

    mol_core = "O=[Sb]1(O[Co]2O[Sb]1O2)=O"
    print(f"\nMaterial Core Structure: {mol_core}")

if __name__ == "__main__":
    run_simulation()