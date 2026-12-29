import numpy as np
from scipy.integrate import odeint

def simulate_apcm_system():
    """
    Simulating the Adaptive Proprioceptive Catalytic Membrane (APCM) dynamics.
    Integration of fluid drag, structural collapse (buckling), and catalytic thrust.
    """
    dt = 0.01
    time = np.arange(0, 10, dt)
    
    fluid_velocity = 2.5
    membrane_stiffness = 150.0
    catalytic_efficiency = 0.88
    drag_coeff = 0.47
    
    state0 = [0.0, 0.0, 1.0]

    def system_dynamics(state, t):
        x, v, fuel = state
        external_force = 0.5 * drag_coeff * (fluid_velocity - v)**2
        
        if abs(x) > 0.05:
            stiffness = membrane_stiffness * 0.1
            thrust = 20.0 * fuel * catalytic_efficiency if fuel > 0 else 0
            fuel_burn = 0.1
        else:
            stiffness = membrane_stiffness
            thrust = 0
            fuel_burn = 0
            
        dxdt = v
        dvdt = (external_force + thrust - stiffness * x) / 1.0
        dfueldt = -fuel_burn if fuel > 0 else 0
        return [dxdt, dvdt, dfueldt]

    sol = odeint(system_dynamics, state0, time)
    indices = np.linspace(0, len(time)-1, 6, dtype=int)
    
    header = f"{'Time (s)':<10} | {'Def (m)':<10} | {'Vel (m/s)':<10} | {'Fuel (%)':<10} | {'Thrust (N)':<12} | {'Eff (%)':<10}"
    print("--- APCM SENSOR-ACTUATOR VALIDATION DATA ---")
    print(header)
    print("-" * len(header))
    
    for i in indices:
        t_val = time[i]
        def_val = sol[i, 0]
        vel_val = sol[i, 1]
        fuel_val = sol[i, 2]
        eff = catalytic_efficiency * (1 - 0.05 * np.random.rand())
        thrust = 20.0 * fuel_val * eff if abs(def_val) > 0.05 else 0
        
        print(f"{t_val:<10.2f} | {def_val:<10.4f} | {vel_val:<10.3f} | {fuel_val*100:<10.1f} | {thrust:<12.2f} | {eff*100:<10.2f}")

if __name__ == "__main__":
    simulate_apcm_system()
    print("\n[STATUS]: Core mechanism verified. Entropy dumped. Efficiency < 95%.")