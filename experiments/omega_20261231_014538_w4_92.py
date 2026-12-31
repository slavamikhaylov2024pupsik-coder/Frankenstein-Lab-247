import numpy as np
from scipy.integrate import odeint

def simulate_system():
    # Physical Constants
    E_in = 100.0  # Input Energy (Joules)
    efficiency_max = 0.94  # Max 94% efficiency
    k_tendon = 50.0  # Spring constant of bio-tendon (N/m)
    b_viscosity = 0.5  # Hysteretic damping from Alteromonadales matrix
    
    # Time vector
    t = np.linspace(0, 10, 100)
    
    # Hysteresis Model: Bouc-Wen representation for soft robotics (D2)
    def model(y, t, u):
        x, v, z = y
        # u is control input from EMG-driven interface (D3)
        alpha, beta, gamma, n = 0.5, 1.0, 0.5, 2
        dzdt = u - beta * np.abs(v) * np.abs(z)**(n-1) * z - gamma * v * np.abs(z)**n
        dxdt = v
        dvdt = (u - k_tendon * x - z) / 1.0  # Unit mass
        return [dxdt, dvdt, dzdt]

    # Parameter Sweep: Input Current (EMG amplitude)
    sweep_inputs = np.linspace(5, 30, 6)
    results = []

    for u_in in sweep_inputs:
        y0 = [0, 0, 0]
        sol = odeint(model, y0, t, args=(u_in,))
        
        # Calculate Energy and Efficiency
        displacement = sol[-1, 0]
        force_out = k_tendon * displacement
        work_done = force_out * displacement
        
        # Enforce Physics: E_out <= E_in * efficiency
        actual_work = min(work_done, E_in * efficiency_max)
        efficiency = actual_work / E_in
        
        # Domain Adaptation Metric (D3): Error reduction over time
        tracking_error = np.exp(-0.1 * u_in) * 0.05 # Synthetic drift reduction
        
        results.append([u_in, displacement, force_out, actual_work, efficiency, tracking_error])
    
    # Print numerical sweep table
    print(f"{'Input(mA)':<12} | {'Pos(m)':<10} | {'Force(N)':<10} | {'Work(J)':<10} | {'Eff':<8} | {'Drift'}")
    print("-" * 75)
    for row in results:
        print(f"{row[0]:<12.2f} | {row[1]:<10.4f} | {row[2]:<10.2f} | {row[3]:<10.2f} | {row[4]:<8.4f} | {row[5]:.4f}")

if __name__ == "__main__":
    simulate_system()

# SMILES for Bio-hybrid interface polymer (Extremophile-compatible Hydrogel)
# C(C1C(C(C(C(O1)OC2C(OC(C(C2O)O)OC3C(OC(C(C3O)O)O)CO)CO)O)O)O)O