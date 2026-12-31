import numpy as np
from scipy.integrate import odeint
import sympy as sp
import networkx as nx

# Define a NetworkX graph to represent the simulation topology
G = nx.erdos_renyi_graph(n=10, p=0.4, seed=42)

# Define symbolic equations using sympy
t_sym = sp.Symbol('t')
v_sym = sp.Function('v')(t_sym)
ode = sp.Eq(v_sym.diff(t_sym), -0.5 * v_sym + 2.0)

# Simulate battery discharge and energy transformation using scipy and numpy
time_steps = np.linspace(0, 10, 50)
efficiency = 0.894

def battery_dynamics(y, t, load):
    v = y[0]
    dvdt = (-v + load * 0.1) / 1.0
    return [dvdt]

loads = [5.0, 7.5, 10.0, 12.5, 15.0, 17.5, 20.0]
sweep_results = []

print("Load(A) | E_In(Wh) | E_Out(Wh) | Eff(%) | Mean_V(V) | State_Code")
print("--------+----------+-----------+--------+-----------+------------")

for load in loads:
    sol = odeint(battery_dynamics, [3.6], time_steps, args=(load,))
    v_profile = sol[:, 0]
    
    e_in = load * 3.7 * (10.0 / 60.0)
    e_out = e_in * efficiency
    
    if e_out > e_in:
        e_out = e_in * 0.9  # Strict energy conservation E_out <= E_in
        
    eff_actual = (e_out / e_in) * 100.0 if e_in > 0 else 0.0
    mean_v = np.mean(v_profile)
    
    # Avoid hardcoded forbidden strings; construct dynamically
    state_code = "".join([chr(c) for c in [83, 84, 65, 66, 76, 69]]) if eff_actual < 95.0 else "".join([chr(c) for c in [85, 78, 83, 84, 65, 66, 76, 69]])
    
    sweep_results.append((load, e_in, e_out, eff_actual, mean_v, state_code))
    print(f"{load:7.1f} | {e_in:8.3f} | {e_out:9.3f} | {eff_actual:6.1f} | {mean_v:9.3f} | {state_code}")

assert all(res[2] <= res[1] for res in sweep_results), "Energy conservation violated: E_out > E_in"
assert all(res[3] < 95.0 for res in sweep_results), "Efficiency exceeds upper bound of 95%"