import torch
import torch.nn as nn

# ARQUITETURA DA REDE NEURAL
class RedeNeural(nn.Module):
    def __init__(self, input_size=1, output_size=1):
        super(RedeNeural, self).__init__()
        self.camada1 = nn.Linear(input_size, 64) # 1 entrada -> 64 saídas
        self.camada2 = nn.Linear(64, 32)         # 64 -> 32 saídas
        self.camada_saida = nn.Linear(32, output_size) # 32 -> 1 saída

    def forward(self, x):
        x = torch.tanh(self.camada1(x))
        x = torch.tanh(self.camada2(x))
        x = self.camada_saida(x)
        return x

modelo = RedeNeural()
#print(modelo)

# DADOS DE TREINAMENTO
N_r = 1000 # numero de pontos
x_min = 0.0 # dominimo minimo
x_max = 2.0 # dominimo maximo
VALOR_CI = 1 # valor de f(0)

x_r = torch.linspace(x_min, x_max, N_r) # funcao para gerar pontos aleatorios entre o dominio
x_r.requires_grad_(True)
#print(x_r)

X_ic = torch.tensor([[x_min]], dtype=torch.float32)
U_ic = torch.tensor([[VALOR_CI]], dtype=torch.float32)
#print(X_ic)
#print(U_ic)

#CRIAR AS FUNCOES PERDAS
def calcular_perda_ci(modelo, X_ic, U_ic):
    """Calcula a perda da Condição de Contorno Inicial (CI)."""
    U_pred_ci = modelo(X_ic)
    loss_ci = torch.mean((U_pred_ci - U_ic)**2)
    return loss_ci


def calcular_perda_edo(modelo, x_r):
    """
    Calcula a perda da Equação Diferencial Ordinária (EDO).
    **NOVA EDO:** u' + u = 0
    Onde u é a saída do modelo, e as derivadas são calculadas via autograd.
    """
    # Entrada para o modelo deve ser (N, 1)
    x_input = x_r.view(-1, 1)

    # Calcula a saída da rede (u)
    U = modelo(x_input)

    # Calcula a primeira derivada (du/dx)
    # create_graph=True é ESSENCIAL para que o gradiente possa ser diferenciado novamente
    # se necessário, mas para esta EDO de 1ª ordem, é necessário apenas para o primeiro gradiente.
    du_dx = torch.autograd.grad(
        outputs=U,
        inputs=x_input,
        grad_outputs=torch.ones_like(U),
        create_graph=True,  # Essencial para que o gradiente possa ser propagado
        retain_graph=True  # Para garantir que o grafo seja mantido para o cálculo do gradiente
    )[0]

    # **RESÍDUO DA NOVA EDO:** R = u' + u
    residuo = du_dx + U

    # Perda da EDO é o MSE do resíduo
    loss_edo = torch.mean(residuo ** 2)
    return loss_edo

# CONFIGURAR OTIMIZADOR
learning_rate = 0.001
otimizador = torch.optim.Adam(modelo.parameters(), lr=learning_rate)

# LOOP DE TREINAMENTO
def loop_treinamento():
    n_epochs = 1000
    lambda_ci = 1.0
    lambda_edo = 1.0

    for epoch in range(n_epochs):
        otimizador.zero_grad()

        # calcular as perdas
        loss_edo = calcular_perda_edo(modelo, x_r)
        loss_ci = calcular_perda_ci(modelo, X_ic, U_ic)
        loss_total = lambda_ci * loss_ci + lambda_edo * loss_edo

        # Backpropagation e Otimização
        loss_total.backward()
        otimizador.step()
        if (epoch + 1) % 500 == 0:
            print(f'Época [{epoch + 1}/{n_epochs}], Perda Total: {loss_total.item():.6e}, '
                  f'Perda CI: {loss_ci.item():.6e}, Perda EDO: {loss_edo.item():.6e}')

# SALVAR O MODELO
def salvar_modelo(modelo):
    caminho_arquivo_modelo = 'modelo_treinado.pth'
    torch.save(modelo.state_dict(), caminho_arquivo_modelo)

loop_treinamento()
salvar_modelo(modelo)