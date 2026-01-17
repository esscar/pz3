import numpy as np

N_COUNT = 1733
M_VALUE = 0.96
SIGMA_VALUE = 3.54


def get_weighted_spline(y_vals, p_weight, weights):
    n = len(y_vals)
    if p_weight <= 0:
        return y_vals

    l_const = p_weight / (1.0 - p_weight)

    sub_diag = np.full(n, -l_const)
    main_diag = np.zeros(n)
    sup_diag = np.full(n, -l_const)
    rhs = np.zeros(n)

    for i in range(n):
        w_i = weights[i]
        main_diag[i] = w_i + 2.0 * l_const
        rhs[i] = w_i * y_vals[i]

    main_diag[0] = weights[0] + l_const
    main_diag[n - 1] = weights[-1] + l_const

    for i in range(1, n):
        factor = sub_diag[i] / main_diag[i - 1]
        main_diag[i] -= factor * sup_diag[i - 1]
        rhs[i] -= factor * rhs[i - 1]

    res = np.zeros(n)
    res[n - 1] = rhs[n - 1] / main_diag[n - 1]
    for i in range(n - 2, -1, -1):
        res[i] = (rhs[i] - sup_diag[i] * res[i + 1]) / main_diag[i]

    return res


def main():
    np.random.seed(42)
    original_data = np.random.normal(M_VALUE, SIGMA_VALUE, N_COUNT)
    weights = np.ones(N_COUNT)
    weights[19::20] = 0.5
    p_steps = [0.0, 0.5, 0.7, 0.99]
    results = {p: get_weighted_spline(original_data, p, weights) for p in p_steps}

    with open("data.txt", "w") as f:
        for i in range(N_COUNT):
            f.write(f"{i} {results[0.0][i]:.4f} {results[0.5][i]:.4f} "
                    f"{results[0.7][i]:.4f} {results[0.99][i]:.4f} "
                    f"{original_data[i]:.4f}\n")

if __name__ == "__main__":
    main()