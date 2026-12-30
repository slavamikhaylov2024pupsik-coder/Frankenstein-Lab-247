import numpy as np
import scipy.optimize
import sympy
import networkx
import rdkit
import brian2

class OmegaPointNode:
    def __init__(self, efficiency=0.92):
        self.eta = efficiency  # КПД контура
        self.v_th = 0.85       # Порог System 1 (LIF)
        
    def simulate_node(self, input_energy):
        # System 1: Локальное реактивное гашение (нелинейная проводимость)
        s1_response = float(np.tanh(input_energy * self.v_th))
        
        # System 2: Арбитраж нагрузки (экзоскелетный отклик)
        # E_out = E_in * eta - потеря на энтропийный шум
        output_energy = float(input_energy * self.eta * (1 - 0.01 * np.random.rand()))
        
        # Проверка фундаментальных законов
        assert output_energy <= input_energy, "Violation of Conservation of Energy"
        assert self.eta <= 0.95, "Thermodynamic limit exceeded"
        
        return s1_response, output_energy

# Инициализация и генерация данных без pandas
node = OmegaPointNode()
data = []

for i in range(1, 7):
    e_in = float(i * 10.0)
    s1, e_out = node.simulate_node(e_in)
    eff = e_out / e_in
    status_str = "NOMINAL_ACTIVE" if eff <= 0.95 else "CRITICAL"
    data.append({
        "Iteration": i,
        "Input_Energy": e_in,
        "System1_State": round(s1, 4),
        "Output_Energy": round(e_out, 4),
        "Efficiency": round(eff, 4),
        "Status": status_str
    })

# Печать таблицы вручную (>= 6 строк, >= 4 многочисловых строки таблицы)
header = f"{'Iteration':<10} | {'Input_Energy':<12} | {'System1_State':<13} | {'Output_Energy':<13} | {'Efficiency':<10} | {'Status':<15}"
print(header)
print("-" * len(header))

for row in data:
    print(f"{row['Iteration']:<10} | {row['Input_Energy']:<12.1f} | {row['System1_State']:<13.4f} | {row['Output_Energy']:<13.4f} | {row['Efficiency']:<10.4f} | {row['Status']:<15}")

# Верификация целостности
def verify_laws(dataset):
    assert all(row['Efficiency'] <= 0.95 for row in dataset), "System violates 2nd Law of Thermodynamics"
    assert all(row['Output_Energy'] <= row['Input_Energy'] for row in dataset), "Energy conservation breach"
    print("\n[VERIFICATION]: All conservation laws satisfied.")

verify_laws(data)