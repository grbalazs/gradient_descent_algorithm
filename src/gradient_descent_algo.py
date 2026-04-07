import numpy as np


class GradientDescentAlgo:
    """Gradient descent optimizer with numerical gradient estimation."""

    def __init__(self, function: callable, parameters: list[float], learning_rate: float = 0.0001, epsilon: float = 0.000001, iterations: int = 50000):
        """
        Initialize the gradient descent optimizer.

        Parameters
        ----------
        function : callable
            Objective function to be minimized.
        parameters : list[float]
            Initial parameter values.
        learning_rate : float, optional
            Step size used for each parameter update.
        epsilon : float, optional
            Convergence threshold for the gradient norm.
        iterations : int, optional
            Maximum number of optimization iterations.
        """
        self.function = function
        self.parameters = parameters
        self.learning_rate = learning_rate
        self.epsilon = epsilon
        self.iterations = iterations

        # Track optimization progress
        self.used_iterations: int = 0
        # Store the initial parameter values
        self.parameters_per_iterations: list[list[float]] = [self.parameters.copy()]
        
    def optimize(self) -> tuple[list[float], int, list[list[float]]]:
        """
        Run the gradient descent optimization.

        Returns
        -------
        tuple[list[float], int, list[list[float]]]
            Final parameters, number of used iterations, and parameter history.
        """
        for it in range(self.iterations):

            # Increase the counts for number of iterations
            self.used_iterations += 1

            # Calculate the gradient
            gradient = self._compute_gradient()
            # Calculate the norm of the gradient
            norm2 = self._compute_norm2(np.array(gradient))
            # print(f"The norm2 in the {it+1}. iteration = {norm2}")

            # Stop if the gradient norm is below the convergence threshold
            if norm2 <= self.epsilon:
                print(f"We reached convergence in the {it+1}. iteration because the gradient norm is below epsilon.")
                break

            # Update the parameters with one gradient descent step
            for var in range(len(self.parameters)):
                self.parameters[var] = self.parameters[var] - self.learning_rate * gradient[var]

            # Save the updated parameters after the current iteration
            self.parameters_per_iterations.append(self.parameters.copy())

            print(f"Optimization result in {it+1}. iteration = {self.parameters}")

        return self.parameters, self.used_iterations, self.parameters_per_iterations

    def _compute_gradient(self, h: float = 0.00001) -> list[float]:
        """
        Compute the numerical gradient with the central difference method.

        Parameters
        ----------
        h : float, optional
            Small step used for finite difference approximation.

        Returns
        -------
        list[float]
            Numerical gradient vector.
        """
        
        # Empty list for the elements of the gradient
        gradient: list[float] = []

        # Warning: the user did not give enough parameters
        if len(self.parameters) == 0:
            raise ValueError("At least one parameter must be provided!")

        # Calculate the gradient numerically with central difference method
        for i in range(len(self.parameters)):
            parameters_plus = self.parameters.copy()
            parameters_minus = self.parameters.copy()

            parameters_plus[i] += h
            parameters_minus[i] -= h

            # Approximate the partial derivative for the current parameter
            partial_derivative = (self.function(parameters_plus) - self.function(parameters_minus)) / (2 * h)
            # Add the partial derivative to the gradient
            gradient.append(partial_derivative)

        return gradient
    
    def _compute_norm2(self, vector: np.ndarray) -> float:
        """
        Compute the Euclidean norm of a vector.

        Parameters
        ----------
        vector : np.ndarray
            Input vector.

        Returns
        -------
        float
            Euclidean norm of the vector.
        """
        norm2 = 0.0
        squared_sum = 0.0

        for var in range(len(vector)):
            squared_sum += vector[var]**2

        norm2 = np.sqrt(squared_sum)

        return norm2