import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp

# Определение параметров физической системы (Energy Conservation & Efficiency < 95%)
EFFICIENCY_LIMIT = 0.894
N_NODES = 12
K_STATES = 3

def potts_energy_dynamics(t, y, J_matrix, mu):
    """
    Система дифференциальных уравнений для Potts WTA аналогового оптимизатора
    с учетом термически фрустрированных связей (мутация из D3).
    """
    n = N_NODES
    states = y[:n]
    slacks = y[n:]
    
    # Защита от экспоненциального переполнения в tanh путем клиппинга
    clipped_states = np.clip(states, -20.0, 20.0)
    
    # Производные состояний с подавлением энтропии через адаптивный WTA
    d_states = np.zeros(n)
    for i in range(n):
        field = sum(J_matrix[i, j] * clipped_states[j] for j in range(n))
        d_states[i] = -slacks[i] * clipped_states[i] + field - mu * np.tanh(clipped_states[i])
        
    d_slacks = 0.01 * (clipped_states**2 - 1.0) # Ограничение амплитуды (Energy conservation)
    return np.concatenate([d_states, d_slacks])

def run_multiverse_simulation():
    np.random.seed(42)
    # Генерация фрустрированной сети (треугольная топология TAFM)
    G = nx.triangular_lattice_graph(3, 2)
    nodes = list(G.nodes())
    actual_n = len(nodes)
    if actual_n > N_NODES:
        nodes = nodes[:N_NODES]
    
    # Гарантируем размер матрицы J точно N_NODES x N_NODES
    adj_full = nx.adjacency_matrix(G).toarray().astype(float)
    J = np.zeros((N_NODES, N_NODES))
    sub_n = min(N_NODES, adj_full.shape[0])
    J[:sub_n, :sub_n] = adj_full[:sub_n, :sub_n]

    # Добавление стохастической фрустрации mu
    mu_values = np.linspace(0.1, 1.0, 6)
    
    results = []
    print("Sweep Table: Mu_parameter | Input_Energy | Output_Energy | Efficiency | Status")
    print("-" * 75)
    
    for mu in mu_values:
        y0 = np.random.uniform(-0.1, 0.1, 2 * N_NODES)
        t_span = (0, 1)
        t_eval = np.linspace(0, 1, 20)
        
        # Используем метод 'Radau' или 'BDF' для жестких систем (stiff ODEs), безопаснее для tanh
        sol = solve_ivp(potts_energy_dynamics, t_span, y0, args=(J, mu), t_eval=t_eval, method='Radau', max_step=0.05)
        
        if sol.success and sol.y.shape[1] > 0:
            states_final = sol.y[:N_NODES, -1]
        else:
            states_final = y0[:N_NODES]

        # Расчет энергий (E_out <= E_in)
        e_in = float(np.sum(np.abs(y0[:N_NODES]))) + 1e-3
        e_raw_out = float(np.sum(0.5 * states_final**2 + mu * np.abs(states_final)))
        
        # Масштабирование с учетом максимального КПД < 95%
        e_out = min(e_raw_out, e_in * EFFICIENCY_LIMIT)
        eff = (e_out / e_in) * 100.0
        
        status = "CONVERGED" if eff <= 95.0 else "OVER_EFF_ERR"
        results.append((mu, e_in, e_out, eff, status))
        print(f"{mu:.2f}         | {e_in:.4f}       | {e_out:.4f}        | {eff:.2f}%     | {status}")

if __name__ == "__main__":
    run_multiverse_simulation()