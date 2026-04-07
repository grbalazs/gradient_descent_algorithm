import matplotlib.pyplot as plt
from src.problems.linear_regression_problem import LinearRegressionProblem


def select_iteration_indices(parameters_per_iterations: list[list[float]], wanted_number_of_lines: int) -> list[int]:
    """
    Select evenly distributed iteration indices for visualization.

    Parameters
    ----------
    parameters_per_iterations : list[list[float]]
        List containing the parameter values for each iteration.
    wanted_number_of_lines : int
        Number of lines to be plotted.

    Returns
    -------
    list[int]
        Selected iteration indices.
    """

    num_of_iterations: int = len(parameters_per_iterations)

    # Handle edge case: no iterations available
    if num_of_iterations == 0:
        return []

    # If zero or negative number of lines is requested,
    # return first and last iteration for minimal visualization
    if wanted_number_of_lines <= 0:
        return [0, num_of_iterations - 1]

    # If more lines are requested than available iterations,
    # limit the number to the maximum possible
    if wanted_number_of_lines > num_of_iterations:
        wanted_number_of_lines = num_of_iterations

    # If only one line is requested, return the initial state
    if wanted_number_of_lines == 1:
        return [0]

    selected_indices: list[int] = []

    # Compute the spacing between the selected iteration indices
    step: float = (num_of_iterations - 1) / (wanted_number_of_lines - 1)

    for line_index in range(wanted_number_of_lines):
        current_index: int = round(line_index * step)

        # Avoid duplicate indices caused by rounding
        if current_index not in selected_indices:
            selected_indices.append(current_index)

    # Ensure that the final iteration is always included
    if selected_indices[-1] != (num_of_iterations - 1):
        selected_indices.append(num_of_iterations - 1)

    return selected_indices


def plot_regression_steps(x_values: list[float], y_values: list[float], parameters_per_iterations: list[list[float]], problem: LinearRegressionProblem, wanted_number_of_lines: int = 28) -> None:
    """
    Plot the regression lines of selected optimization steps.

    Parameters
    ----------
    x_values : list[float]
        Input x values of the dataset.
    y_values : list[float]
        Target y values of the dataset.
    parameters_per_iterations : list[list[float]]
        Parameter values stored during optimization.
    problem : LinearRegressionProblem
        Linear regression problem instance used for prediction.
    wanted_number_of_lines : int, optional
        Number of regression lines to display, by default 28.
    """

    selected_indices: list[int] = select_iteration_indices(parameters_per_iterations=parameters_per_iterations, wanted_number_of_lines=wanted_number_of_lines)

    # Plot the data points
    plt.scatter(x_values, y_values, color="blue")

    # Plot regression lines for selected iterations
    for drawn_line_index in range(len(selected_indices)):
        iteration_index: int = selected_indices[drawn_line_index]

        # Slope and intercept of the current line
        slope: float = parameters_per_iterations[iteration_index][0]
        intercept: float = parameters_per_iterations[iteration_index][1]

        y_predicted_values: list[float] = []

        # Compute predicted y values for the current parameters
        for x_value in x_values:
            current_y: float = problem.predict(x_value, [slope, intercept])
            y_predicted_values.append(current_y)

        # Highlight the initial regression line
        if drawn_line_index == 0:
            plt.plot(x_values, y_predicted_values, color="red", marker=".", linestyle="--")
        # Highlight the final regression line
        elif drawn_line_index == len(selected_indices) - 1:
            plt.plot(x_values, y_predicted_values, color="black", marker=".")
        # Plot intermediate regression lines
        else:
            plt.plot(x_values, y_predicted_values, color="grey", marker=".", linestyle="--")

    # The title of the plot
    plt.title("Lines of the steps of the linear regression")
    # x and y labels of the plot
    plt.xlabel("x coordinate")
    plt.ylabel("y coordinate")
    plt.show()