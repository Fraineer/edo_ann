import torch
import matplotlib.pyplot as plt
from modelo_pinn import RedeNeural
from sol_analitica import sol_analitica
from met_euler import euler

# CARREGAR O MODELO_TREINADO SALVO
modelo_carregado = RedeNeural(input_size=1, output_size=1)
caminho_arquivo_modelo = 'modelo_treinado.pth'
modelo_carregado.load_state_dict(torch.load(caminho_arquivo_modelo)) # carrega o "modelo_carregado" com os pesos salvos em "caminho_arquivo_modelo"

modelo_carregado.eval() # ativar modo de avaliacao do modelo

# CRIACAO DO GRAFICO
x_min = 0.0
x_max = 2.0
N_pontos_grafico = 200

x_plot = torch.linspace(x_min, x_max, N_pontos_grafico, dtype=torch.float32)

x_input_plot = x_plot.view(-1, 1)
with torch.no_grad():
    U_pred = modelo_carregado(x_input_plot)

x_numpy = x_plot.numpy()
U_pred_numpy = U_pred.numpy()
plt.figure(figsize=(10, 6))

# plotar a solucao predita pela rede neural
plt.plot(x_numpy, U_pred_numpy, label='Solução da PINN)', color='red', linewidth=2)

# plotar a solucao analitica
U_analitica = sol_analitica(x_plot)
U_analitica_numpy = U_analitica.numpy()
plt.plot(x_numpy, U_analitica_numpy, label='Solução Analítica', color='blue', linestyle='--')

# plotar euler
x_euler, y_euler = euler()
plt.plot(x_euler, y_euler, 'o-', label=f'Método de Euler', color='green', markersize=6, linewidth=1)

plt.title('Solução da Equação Diferencial')
plt.xlabel('x')
plt.ylabel('Y(x)')
plt.legend()
plt.grid(True)
plt.show()