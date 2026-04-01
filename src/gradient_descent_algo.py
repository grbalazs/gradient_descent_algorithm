import numpy as np


class GradientDescentAlgo:
    """This class represents the Gradient Descent algorithm."""

    def __init__(self, function: callable, theta: list, learning_rate: float = 0.001, epsilon: float = 0.000001, iterations: int = 50000):
        self.function = function
        self.theta = theta
        self.learning_rate = learning_rate
        self.epsilon = epsilon
        self.iterations = iterations
        
    def optimize(self):
        for it in range(self.iterations):

            gradient = self._compute_gradient()
            norm2 = self._compute_norm2(np.array(gradient))
            print(f"The norm2 in the {it}. iteration = {norm2}")

            if norm2 <= self.epsilon:
                print(f"We reached convergence in the {it}. iteration because the gradient norm is below epsilon.")
                break

            for var in range(len(self.theta)):
                self.theta[var] = self.theta[var] - self.learning_rate * gradient[var]

            print(f"Optimization result in {it+1}. iteration = {self.theta}")

        return self.theta

    def _compute_gradient(self, h: float = 0.00001) -> list[float]:
        """Compute gradient numerically with central difference for any dimension."""
        
        gradient = []

        if len(self.theta) == 0:
            raise ValueError("There is a problem: you did not give any parameters!")

        for i in range(len(self.theta)):
            theta_plus = self.theta.copy()
            #print(f"Theta_plus in the {i+1}. iteration = {theta_plus}")
            theta_minus = self.theta.copy()
            #print(f"Theta_minus in the {i+1}. iteration = {theta_minus}")

            theta_plus[i] += h
            #print(f"Theta_plus + h in the {i+1}. iteration = {theta_plus}")
            theta_minus[i] -= h
            #print(f"Theta_minus - h in the {i+1}. iteration = {theta_minus}")

            partial_derivative = (self.function(theta_plus) - self.function(theta_minus)) / (2 * h)
            #print(f"Partial_derivative in the {i+1}. iteration = {partial_derivative}")
            gradient.append(partial_derivative)
            #print(f"Gradient after the {i+1}. iteration = {gradient}")

        return gradient
    
    def _compute_norm2(self, vector: np.ndarray):
        
        norm2 = 0.0
        squared_sum = 0.0

        for var in range(len(vector)):
            squared_sum += vector[var]**2

        norm2 = np.sqrt(squared_sum)

        return norm2