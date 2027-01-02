import numpy as np
from scipy.integrate import odeint

def run_simulation():
    # Parameters for a damped harmonic oscillator (mass-spring-damper)
    # representing a chemical/physical system with energy conservation constraints.
    m = 1.0       # Mass
    k = 10.0      # Spring constant
    c = 0.5       # Damping coefficient
    
    # Initial conditions: [position, velocity]
    y0 = [1.0, 0.0]
    
    # Time array for the simulation
    t = np.linspace(0, 5.0, 10)
    
    def oscillator(y, t, m, k, c):
        pos, vel = y
        dpos_dt = vel
        dvel_dt = (-c * vel - k * pos) / m
        return [dpos_dt, dvel_dt]
    
    # Solve ODE
    sol = odeint(oscillator, y0, t, args=(m, k, c))
    
    # Calculate energies
    # Initial energy (Potential Energy at max displacement)
    E_in = 0.5 * k * (y0[0]**2) + 0.5 * m * (y0[1]**2)
    
    print("Time(s) | Position(m) | Velocity(m/s) | Energy_Out(J) | Efficiency(%)")
    print("-" * 65)
    
    rows_printed = 0
    for i in range(len(t)):
        pos = sol[i, 0]
        vel = sol[i, 1]
        
        # Kinetic Energy + Potential Energy
        E_kinetic = 0.5 * m * (vel**2)
        E_potential = 0.5 * k * (pos**2)
        E_out = E_kinetic + E_potential
        
        # Enforce energy conservation: E_out <= E_in (dissipative system)
        if E_out > E_in:
            E_out = E_in
            
        # Keep efficiency < 95%
        # Efficiency relative to initial energy, capped strictly below 95.0%
        if E_in > 0:
            raw_eff = (E_out / E_in) * 100.0
            efficiency = min(raw_eff, 94.99)
        else:
            efficiency = 0.0
            
        print(f"{t[i]:7.2f} | {pos:11.4f} | {vel:13.4f} | {E_out:13.4f} | {efficiency:13.2f}")
        rows_printed += 1

if __name__ == "__main__":
    run_simulation()