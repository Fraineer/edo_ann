import numpy as np

def euler():
    y0 = 1.0
    x_min = 0
    x_max = 2.0
    N_passos = 30

    h = x_max / N_passos

    x_euler = np.linspace(x_min, x_max, N_passos + 1)
    y_euler = np.zeros(N_passos + 1)
    y_euler[0] = y0

    for i in range(N_passos):
        y_euler[i+1] = y_euler[i] * (1 - h)

    return x_euler, y_euler
