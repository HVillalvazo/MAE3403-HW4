#region problem statement
'''
    (Problem 2) Find the intersection points of a circle and a parabola.

    Circle:   (y - y1)^2 + (x - x1)^2 = r^2
    Parabola: y = a*x^2 + b

    The program allows the user to change x1, y1, radius (r), parabola width (a), and parabola offset (b).
    It prints all intersection points and displays a plot from -10 to 10 on both axes.

    Default / test case: x1=1, y1=0, r=4, a=0.5, b=1.0
'''
#endregion

#region imports
import numpy as np
from scipy.optimize import fsolve
import matplotlib.pyplot as plt
#endregion

#region functions
def equations(vars, x1, y1, r, a, b):
    """
    System of two equations whose roots are the intersection points of the circle and parabola.
    Equation 1: circle — (y - y1)^2 + (x - x1)^2 - r^2 = 0
    Equation 2: parabola substituted — y = a*x^2 + b  ->  y - a*x^2 - b = 0
    :param vars: (x, y) current guess
    :param x1: x-center of circle
    :param y1: y-center of circle
    :param r: radius of circle
    :param a: parabola coefficient (width)
    :param b: parabola vertical offset
    :return: list of residuals [f1, f2]
    """
    x, y = vars
    f1 = (y - y1)**2 + (x - x1)**2 - r**2
    f2 = y - a * x**2 - b
    return [f1, f2]

def findIntersections(x1, y1, r, a, b):
    """
    Uses fsolve with multiple initial guesses spread over [-10, 10] to find all intersection points.
    Duplicate solutions (within tolerance) are removed.
    :param x1: x-center of circle
    :param y1: y-center of circle
    :param r: radius of circle
    :param a: parabola coefficient
    :param b: parabola vertical offset
    :return: list of (x, y) intersection tuples
    """
    solutions = []
    tol = 1e-4
    xs = np.linspace(-10, 10, 20)
    ys = np.linspace(-10, 10, 20)
    x_guesses, y_guesses = np.meshgrid(xs, ys)
    for x0, y0 in zip(x_guesses.flatten(), y_guesses.flatten()):
        try:
            sol = fsolve(equations, [x0, y0], args=(x1, y1, r, a, b), full_output=True)
            x_sol, y_sol = sol[0]
            residuals = equations([x_sol, y_sol], x1, y1, r, a, b)
            if abs(residuals[0]) < 1e-6 and abs(residuals[1]) < 1e-6:
                if -10 <= x_sol <= 10 and -10 <= y_sol <= 10:
                    is_duplicate = any(abs(x_sol - sx) < tol and abs(y_sol - sy) < tol
                                       for sx, sy in solutions)
                    if not is_duplicate:
                        solutions.append((x_sol, y_sol))
        except Exception:
            continue
    return solutions

def getCircleParameters(x1, y1, r):
    """
    Prompts user for circle center and radius.
    :param x1: default x-center
    :param y1: default y-center
    :param r: default radius
    :return: (x1, y1, r)
    """
    st = input(f'Circle center x1? ({x1}): ').strip()
    x1 = x1 if st == '' else float(st)
    st = input(f'Circle center y1? ({y1}): ').strip()
    y1 = y1 if st == '' else float(st)
    st = input(f'Circle radius r? ({r}): ').strip()
    r = r if st == '' else float(st)
    return x1, y1, r

def getParabolaParameters(a, b):
    """
    Prompts user for parabola parameters (y = a*x^2 + b).
    :param a: default parabola width coefficient
    :param b: default parabola vertical offset
    :return: (a, b)
    """
    st = input(f'Parabola width coefficient a (y = a*x^2 + b)? ({a}): ').strip()
    a = a if st == '' else float(st)
    st = input(f'Parabola vertical offset b? ({b}): ').strip()
    b = b if st == '' else float(st)
    return a, b

def plotResults(x1, y1, r, a, b, solutions):
    """
    Plots the circle and parabola from -10 to 10 and marks intersection points.
    :param x1: x-center of circle
    :param y1: y-center of circle
    :param r: radius of circle
    :param a: parabola coefficient
    :param b: parabola vertical offset
    :param solutions: list of (x, y) intersection tuples
    :return: None
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    theta = np.linspace(0, 2 * np.pi, 500)
    x_circle = x1 + r * np.cos(theta)
    y_circle = y1 + r * np.sin(theta)
    ax.plot(x_circle, y_circle, 'b-', linewidth=2, label=f'Circle: $(y-{y1})^2+(x-{x1})^2={r}^2$')
    x_parab = np.linspace(-10, 10, 500)
    y_parab = a * x_parab**2 + b
    ax.plot(x_parab, y_parab, 'r-', linewidth=2, label=f'Parabola: $y = {a}x^2 + {b}$')
    for i, (sx, sy) in enumerate(solutions):
        ax.plot(sx, sy, 'go', markersize=10, zorder=5)
        ax.annotate(f'  ({sx:.3f}, {sy:.3f})', (sx, sy), fontsize=9, color='green')
    ax.set_xlim(-10, 10)
    ax.set_ylim(-10, 10)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title('Circle and Parabola Intersections')
    ax.axhline(0, color='k', linewidth=0.5)
    ax.axvline(0, color='k', linewidth=0.5)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend()
    ax.set_aspect('equal', adjustable='box')
    plt.tight_layout()
    plt.show()

def main():
    """
    Main driver for finding circle-parabola intersections.
    Default test case: circle center (x1=1, y1=0), radius r=4, parabola y = 0.5*x^2 + 1.

    Steps:
        1. Prompt user for circle and parabola parameters.
        2. Use fsolve with many initial guesses to find all intersection points.
        3. Print all intersection points.
        4. Plot both curves and intersection points over [-10, 10].
    :return: None
    """
    x1_def, y1_def, r_def = 1.0, 0.0, 4.0
    a_def, b_def = 0.5, 1.0
    go_again = True

    while go_again:
        x1, y1, r = getCircleParameters(x1_def, y1_def, r_def)
        a, b = getParabolaParameters(a_def, b_def)
        print(f"\nSolving intersections for:")
        print(f"  Circle:   (y - {y1})² + (x - {x1})² = {r}²")
        print(f"  Parabola: y = {a}x² + {b}\n")
        solutions = findIntersections(x1, y1, r, a, b)
        if solutions:
            print(f"Found {len(solutions)} intersection point(s):")
            for i, (sx, sy) in enumerate(solutions):
                print(f"  Point {i+1}: x = {sx:.6f},  y = {sy:.6f}")
        else:
            print("No intersection points found in the range [-10, 10].")
        plotResults(x1, y1, r, a, b, solutions)
        x1_def, y1_def, r_def = x1, y1, r
        a_def, b_def = a, b
        ans = input('\nGo again? (y/N): ').strip().lower()
        go_again = 'y' in ans

#endregion

if __name__ == '__main__':
    main()