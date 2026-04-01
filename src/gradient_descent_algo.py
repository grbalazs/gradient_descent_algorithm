import numpy as np


class GradientDescentAlgo:
    """This class represents the Gradient Descent algorithm."""

    def __init__(self, function: callable, parameters: list, learning_rate: float = 0.0001, epsilon: float = 0.000001, iterations: int = 50000):
        self.function = function
        self.parameters = parameters
        self.learning_rate = learning_rate
        self.epsilon = epsilon
        self.iterations = iterations
        
    def optimize(self):
        for it in range(self.iterations):

            gradient = self._compute_gradient()
            norm2 = self._compute_norm2(np.array(gradient))
            print(f"The norm2 in the {it+1}. iteration = {norm2}")

            if norm2 <= self.epsilon:
                print(f"We reached convergence in the {it+1}. iteration because the gradient norm is below epsilon.")
                break

            for var in range(len(self.parameters)):
                self.parameters[var] = self.parameters[var] - self.learning_rate * gradient[var]

            print(f"Optimization result in {it+1}. iteration = {self.parameters}")

        return self.parameters

    def _compute_gradient(self, h: float = 0.00001) -> list[float]:
        """Compute gradient numerically with central difference for any dimension."""
        
        gradient = []

        if len(self.parameters) == 0:
            raise ValueError("There is a problem: you did not give any parameters!")

        for i in range(len(self.parameters)):
            parameters_plus = self.parameters.copy()
            #print(f"parameters_plus in the {i+1}. iteration = {parameters_plus}")
            parameters_minus = self.parameters.copy()
            #print(f"parameters_minus in the {i+1}. iteration = {parameters_minus}")

            parameters_plus[i] += h
            #print(f"parameters_plus + h in the {i+1}. iteration = {parameters_plus}")
            parameters_minus[i] -= h
            #print(f"parameters_minus - h in the {i+1}. iteration = {parameters_minus}")

            partial_derivative = (self.function(parameters_plus) - self.function(parameters_minus)) / (2 * h)
            #print(f"Partial_derivative in the {i+1}. iteration = {partial_derivative}")
            gradient.append(partial_derivative)
            #print(f"Gradient after the {i+1}. iteration = {gradient}")

        return gradient
    
    def _compute_norm2(self, vector: np.ndarray) -> float:
        
        norm2 = 0.0
        squared_sum = 0.0

        for var in range(len(vector)):
            squared_sum += vector[var]**2

        norm2 = np.sqrt(squared_sum)

        return norm2