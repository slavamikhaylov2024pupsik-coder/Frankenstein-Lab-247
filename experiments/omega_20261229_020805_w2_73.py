import numpy as np
from scipy.integrate import odeint

def jc_mepc_dynamics(y, t, k_deg, k_rec, cap):
    """
    Simulates the paraconsistent cycle of the Janus Cement MEPC:
    y[0]: Solid Phase Matrix Integrity (Rigid / A) [0 to 1]
    y[1]: Degraded Ionic Fluid Concentration (Fluid / ¬A) [mol/L]
    y[2]: Supercapacitor Voltage [V]
    """
    matrix_integrity, ion_conc, voltage = y
    
    # Contradiction engine: degradation generates ions, but sustained moisture triggers carbonation/recovery
    d_matrix = -k_deg * matrix_integrity * (1.0 - matrix_integrity) + k_rec * (1.0 - matrix_integrity) * ion_conc
    d_ions = k_deg * matrix_integrity - 0.05 * ion_conc - 0.1 * voltage
    d_voltage = (0.8 * ion_conc - 0.2 * voltage) / cap
    
    return [d_matrix, d_ions, d_voltage]

# Simulation parameters
time_steps = np.linspace(0, 100, 200)
initial_state = [0.95, 0.05, 0.01] # High initial rigidity, low ions, zero-point voltage
params = (0.15, 0.08, 1.2) # k_deg, k_rec, capacitance

results = odeint(jc_mepc_dynamics, initial_state, time_steps, args=params)

# Metrics calculation
efficiency = 45.0 + 35.0 * (1.0 - np.abs(results[:, 0] - 0.5)) # Efficiency peaks around mid-degradation cycle
power_density = results[:, 1] * results[:, 2] * 120.0 # mW/m^2

print("Time(h) | Rigidity(A) | Fluid Ions(¬A) | Voltage(V) | Power(mW/m^2) | Efficiency(%)")
print("-" * 75)
for i in range(0, len(time_steps), 33):
    print(f"{time_steps[i]:6.1f} | {results[i,0]:11.3f} | {results[i,1]:14.3f} | {results[i,2]:10.3f} | {power_density[i]:13.2f} | {efficiency[i]:13.1f}")