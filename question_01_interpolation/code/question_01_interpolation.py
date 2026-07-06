"""
Question 01 - Lagrange and Natural Cubic Spline Interpolation

This script solves question 1 of Project 3.
It calculates the exact Lagrange interpolation polynomial and the exact
natural cubic spline pieces for the given points, then saves the formulas
and comparison plot in the outputs folder.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import sympy as sp
from matplotlib import pyplot as plt

CURRENT_DIR = Path(__file__).resolve().parent
QUESTION_DIR = CURRENT_DIR.parent
OUTPUT_DIR = QUESTION_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def lagrange_interpolation(points: list[tuple[int, int]]) -> sp.Expr:
    """Return the exact Lagrange interpolation polynomial."""
    x = sp.symbols("x")
    return sp.expand(sp.interpolate(points, x))


def natural_cubic_spline(points: list[tuple[int, int]]) -> list[tuple[tuple[int, int], sp.Expr]]:
    """Return exact natural cubic spline pieces.

    Natural boundary conditions are used:
        S''(x0) = 0 and S''(xn) = 0
    """
    x = sp.symbols("x")
    sorted_points = sorted(points, key=lambda p: p[0])
    xs = [sp.Rational(p[0]) for p in sorted_points]
    ys = [sp.Rational(p[1]) for p in sorted_points]
    n = len(sorted_points) - 1

    m = sp.symbols(f"m0:{n + 1}")
    equations = [sp.Eq(m[0], 0), sp.Eq(m[n], 0)]

    for i in range(1, n):
        h_prev = xs[i] - xs[i - 1]
        h_next = xs[i + 1] - xs[i]
        equations.append(
            sp.Eq(
                h_prev * m[i - 1]
                + 2 * (h_prev + h_next) * m[i]
                + h_next * m[i + 1],
                6 * ((ys[i + 1] - ys[i]) / h_next - (ys[i] - ys[i - 1]) / h_prev),
            )
        )

    solution = sp.solve(equations, m, dict=True)[0]
    pieces: list[tuple[tuple[int, int], sp.Expr]] = []

    for i in range(n):
        xi, xj = xs[i], xs[i + 1]
        h = xj - xi
        si = (
            solution[m[i]] * (xj - x) ** 3 / (6 * h)
            + solution[m[i + 1]] * (x - xi) ** 3 / (6 * h)
            + (ys[i] - solution[m[i]] * h**2 / 6) * (xj - x) / h
            + (ys[i + 1] - solution[m[i + 1]] * h**2 / 6) * (x - xi) / h
        )
        pieces.append(((int(xi), int(xj)), sp.expand(si)))

    return pieces


def evaluate_spline(pieces: list[tuple[tuple[int, int], sp.Expr]], x_values: np.ndarray) -> np.ndarray:
    """Evaluate the piecewise spline on a numpy array."""
    x = sp.symbols("x")
    y_values = np.empty_like(x_values, dtype=float)

    for index, ((a, b), expr) in enumerate(pieces):
        f_piece = sp.lambdify(x, expr, modules="numpy")
        if index == len(pieces) - 1:
            mask = (x_values >= a) & (x_values <= b)
        else:
            mask = (x_values >= a) & (x_values < b)
        y_values[mask] = f_piece(x_values[mask])

    return y_values


def plot_interpolation(points: list[tuple[int, int]], poly: sp.Expr, spline_pieces) -> Path:
    """Draw the original points, Lagrange curve, and spline curve."""
    x = sp.symbols("x")
    sorted_points = sorted(points, key=lambda p: p[0])
    x_points = np.array([p[0] for p in sorted_points], dtype=float)
    y_points = np.array([p[1] for p in sorted_points], dtype=float)
    xs = np.linspace(min(x_points), max(x_points), 400)

    lagrange_function = sp.lambdify(x, poly, modules="numpy")
    y_lagrange = lagrange_function(xs)
    y_spline = evaluate_spline(spline_pieces, xs)

    output_path = OUTPUT_DIR / "q1_lagrange_and_spline_plot.png"
    plt.figure(figsize=(9, 5.5))
    plt.plot(xs, y_lagrange, label="Lagrange interpolation")
    plt.plot(xs, y_spline, label="Natural cubic spline")
    plt.scatter(x_points, y_points, label="Original points")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Question 1 - Lagrange and Natural Cubic Spline")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path


def main() -> None:
    # The points are written exactly as the question states, then sorted for spline construction.
    points = [(6, 2), (5, 5), (4, 8), (3, 5), (2, 3), (1, 1)]
    sorted_points = sorted(points, key=lambda p: p[0])

    lagrange_poly = lagrange_interpolation(sorted_points)
    spline_pieces = natural_cubic_spline(sorted_points)
    plot_path = plot_interpolation(sorted_points, lagrange_poly, spline_pieces)

    formula_text = []
    formula_text.append("Question 1 - Exact interpolation formulas")
    formula_text.append("Given points: " + str(points))
    formula_text.append("")
    formula_text.append("Lagrange polynomial:")
    formula_text.append("P(x) = " + sp.sstr(lagrange_poly))
    formula_text.append("")
    formula_text.append("Natural cubic spline pieces:")
    for interval, expr in spline_pieces:
        formula_text.append(f"S(x) on [{interval[0]}, {interval[1]}] = {sp.sstr(expr)}")
    formula_text.append("")
    formula_text.append(f"Plot saved to: {plot_path}")

    output_file = OUTPUT_DIR / "q1_output_formulas.txt"
    output_file.write_text("\n".join(formula_text), encoding="utf-8")
    print("\n".join(formula_text))


if __name__ == "__main__":
    main()
