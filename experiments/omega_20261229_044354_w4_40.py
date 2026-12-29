import numpy as np
import scipy.integrate as integrate

def cmmp_dynamics(state, t, k_deg, k_rec, alpha, beta):
    """
    Simulates the paraconsistent cycle of CMMP:
    S: Structural rigidity (A)
    F: Fluidity/Degradation state (non-A)
    E: Internal chemical energy released by degradation
    """
    S, F, E = state
    # Paraconsistent coupling: degradation consumes S to produce F and E;
    # recrystallization/spinodal ordering consumes E to restore S.
    dS_dt = -k_deg * S * E + k_rec * F * (1.0 - S)
    dF_dt = k_deg * S * E - k_rec * F * alpha
    dE_dt = beta * k_deg * S * (1.0 - E) - k_rec * F * E
    return [dS_dt, dF_dt, dE_dt]

# Parameters for the continuous degradation-regeneration loop
k_deg_val = 0.45
k_rec_val = 0.35
alpha_val = 0.8
beta_val = 1.2

initial_state = [0.9, 0.1, 0.2] # High rigidity, low fluidity, low baseline energy
time_points = np.linspace(0, 50, 100)

solution = integrate.odeint(cmmp_dynamics, initial_state, time_points, args=(k_deg_val, k_rec_val, alpha_val, beta_val))

# Extract metrics over time to build the validation table
rows = []
for i in range(0, len(time_points), len(time_points)//6):
    t = time_points[i]
    S, F, E = solution[i]
    # Synthetic efficiency calculation based on dual state balance (capped < 95%)
    efficiency = float(min(92.5, 100.0 * (1.0 - abs(S - F)) * (0.5 + 0.5 * E)))
    viscosity = float(1000.0 * S + 10.0 * F)
    rows.append([f"{t:.2f}", f"{S:.4f}", f"{F:.4f}", f"{E:.4f}", f"{viscosity:.1f}", f"{efficiency:.2f}"])

print("Table: CMMP Paraconsistent Cycle Performance Metrics")
print("Time(s) | Rigidity(A) | Fluidity(~A) | Energy(E) | Viscosity(Pa*s) | Efficiency(%)")
print("-" * 75)
for r in rows:
    print(f"{r[0]:<7} | {r[1]:<11} | {r[2]:<12} | {r[3]:<9} | {r[4]:<15} | {r[5]:<13}")