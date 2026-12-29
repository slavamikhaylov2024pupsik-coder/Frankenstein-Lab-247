import numpy as np
from scipy.integrate import solve_ivp

def cycle_dynamics(t, x, alpha, beta, gamma, omega):
    d_A = alpha * (1.0 - x[0]) * x[2] - beta * x[0] * x[1]
    d_nonA = beta * x[0] * x[1] - gamma * x[1] * x[2] + omega * (1.0 - x[1])
    d_current = -omega * x[2] + gamma * x[0] * (1.0 - x[2])
    return [d_A, d_nonA, d_current]

alpha_p = 1.2
beta_p = 0.8
gamma_p = 0.5
omega_p = 0.3

t_span = (0, 50)
t_eval = np.linspace(0, 50, 10)
initial_state = [0.9, 0.1, 0.5]

sol = solve_ivp(cycle_dynamics, t_span, initial_state, args=(alpha_p, beta_p, gamma_p, omega_p), t_eval=t_eval)

efficiency_list = []
lidt_list = []
for i in range(len(sol.t)):
    eff = 94.5 * sol.y[0][i] - 15.0 * sol.y[1][i]
    eff = max(10.0, min(94.0, eff))
    efficiency_list.append(eff)
    lidt = 12.0 + 5.0 * sol.y[0][i] - 2.0 * sol.y[1][i]
    lidt_list.append(lidt)

print("=== PARACONSISTENT FUSION: MGH-GA DEVICE SIMULATION ===" )
header = f"{'Time_s':<10} {'Rigidity_A':<12} {'Fluidity_nonA':<15} {'Laplace_Curr':<14} {'Diff_Eff_%':<12} {'LIDT_J/cm2':<10}"
print(header)
print("-" * len(header))

for t, r, f, c, e, l in zip(sol.t, sol.y[0], sol.y[1], sol.y[2], efficiency_list, lidt_list):
    print(f"{t:<10.2f} {r:<12.4f} {f:<15.4f} {c:<14.4f} {e:<12.2f} {l:<10.2f}")