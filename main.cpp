#include <iostream>
#include <vector>
#include <random>
#include <fstream>
#include <iomanip>

const int N = 1733; 
const double M = 0.96; 
const double SIGMA = 3.54; 

std::vector<double> solve_spline(const std::vector<double>& y, double p) {
    int n = y.size();
    std::vector<double> g(n);
    if (p <= 0.0) return y;

    double lambda = p / (1.0 - p);

    std::vector<double> a(n, -lambda);
    std::vector<double> b(n);
    std::vector<double> c(n, -lambda);
    std::vector<double> d(n);

    for (int i = 0; i < n; i++) {
        double w_i = ((i + 1) % 20 == 0) ? 0.5 : 1.0;
        b[i] = w_i + 2.0 * lambda;
        d[i] = w_i * y[i];
    }

    double w_start = 1.0;
    double w_end = (n % 20 == 0) ? 0.5 : 1.0;
    b[0] = w_start + lambda;
    b[n - 1] = w_end + lambda;

    for (int i = 1; i < n; i++) {
        double m = a[i] / b[i - 1];
        b[i] -= m * c[i - 1];
        d[i] -= m * d[i - 1];
    }
    g[n - 1] = d[n - 1] / b[n - 1];
    for (int i = n - 2; i >= 0; i--) {
        g[i] = (d[i] - c[i] * g[i + 1]) / b[i];
    }
    return g;
}

int main() {
    std::mt19937 gen(42);
    std::normal_distribution<double> dist(M, SIGMA);
    std::vector<double> f_x(N);
    for (int i = 0; i < N; ++i) f_x[i] = dist(gen);

    auto s1 = solve_spline(f_x, 0.0);
    auto s2 = solve_spline(f_x, 0.5);
    auto s3 = solve_spline(f_x, 0.7);
    auto s4 = solve_spline(f_x, 0.99);

    std::ofstream file("data.txt");
    for (int i = 0; i < N; ++i) {
        file << i << " "
            << s1[i] << " "
            << s2[i] << " "
            << s3[i] << " "
            << s4[i] << " "
            << f_x[i] << "\n";
    }
    return 0;
}