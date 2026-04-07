from src.gradient_descent_algo import GradientDescentAlgo
from src.problems.linear_regression_problem import LinearRegressionProblem
from src.visualization.regression_plotter import plot_regression_steps


def run_linear_regression_example() -> None:
    """
    Run the linear regression example with gradient descent.
    """

    # Example dataset
    x_values: list[float] = [1, 2, 3, 4, 5, 6, 7, 8]
    y_values: list[float] = [3, 1.2, 5.8, 6.5, 4.7, 9.3, 10.8, 12.5]

    problem: LinearRegressionProblem = LinearRegressionProblem(x_values, y_values)

    # Initial guess for slope and intercept
    starting_parameters: list[float] = [5.0, 20.0]

    # Initialize the Gradient Descent Algorithm
    gradient_descent: GradientDescentAlgo = GradientDescentAlgo(function=problem.loss, parameters=starting_parameters, learning_rate=0.01)

    # Minimize the loss function with the gradient descent algorithm
    optimized_parameters, used_iterations, parameters_per_iterations = gradient_descent.optimize()

    # Plot the lines of the selected steps
    plot_regression_steps(x_values=x_values, y_values=y_values, parameters_per_iterations=parameters_per_iterations, problem=problem, wanted_number_of_lines=28)

    formatted_parameters: list[str] = list(map("{:.04f}".format, optimized_parameters))
    print(f"Optimized parameters = {formatted_parameters}")
    print(f"Used iterations = {used_iterations}")

if __name__ == "__main__":
    run_linear_regression_example()