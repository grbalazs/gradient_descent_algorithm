class LinearRegressionProblem:
    """Represent a simple linear regression optimization problem."""

    def __init__(self, x_values: list[float], y_values: list[float]) -> None:
        """
        Initialize the linear regression problem.

        Parameters
        ----------
        x_values : list[float]
            Input values of the dataset.
        y_values : list[float]
            Target values of the dataset.
        """

        # Reject datasets with different numbers of x and y values
        if len(x_values) != len(y_values):
            raise ValueError("The number of x values and y values must be equal.")

        # Reject an empty dataset
        if len(x_values) == 0:
            raise ValueError("The dataset must not be empty.")

        self.x_values = x_values
        self.y_values = y_values

    def loss(self, parameters: list[float]) -> float:
        """
        Compute the mean squared error for the given parameters.

        Parameters
        ----------
        parameters : list[float]
            Model parameters in the form [slope, intercept].

        Returns
        -------
        float
            Mean squared error value.
        """

        # Linear regression requires exactly two parameters
        if len(parameters) != 2:
            raise ValueError("Linear regression expects exactly 2 parameters: slope and intercept.")

        slope: float = parameters[0]
        intercept: float = parameters[1]

        loss: float = 0.0
        number_of_examples: int = len(self.x_values)

        # Calculate the loss
        for example_index in range(number_of_examples):
            prediction: float = slope * self.x_values[example_index] + intercept
            loss += (prediction - self.y_values[example_index]) ** 2

        return loss / number_of_examples

    def predict(self, x: float, parameters: list[float]) -> float:
        """
        Predict the y value for a given x and parameter pair.

        Parameters
        ----------
        x : float
            Input x value.
        parameters : list[float]
            Model parameters in the form [slope, intercept].

        Returns
        -------
        float
            Predicted y value.
        """

        if len(parameters) != 2:
            raise ValueError("Linear regression expects exactly 2 parameters: slope and intercept.")

        slope: float = parameters[0]
        intercept: float = parameters[1]

        predicted_f = slope * x + intercept

        return predicted_f