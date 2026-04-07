# Gradient Descent Algorithm

This project provides a modular implementation of the **gradient descent optimization algorithm** in Python.

The implementation follows an **object-oriented design**, making it reusable and easily extendable for different optimization problems.  
As a demonstration, the project applies gradient descent to a **linear regression problem** and visualizes the optimization process step by step.

---

## 🚀 Features

- Generic gradient descent optimizer
- Numerical gradient computation (central difference method)
- Object-oriented design
- Modular structure (separate optimization, problem, and visualization logic)
- Linear regression example
- Step-by-step visualization of the optimization process

---

## 📁 Project Structure
```
src/
│
├── gradient_descent_algo.py # Core optimization algorithm
│
├── problems/
│   └── linear_regression_problem.py # Linear regression loss and prediction
│
├── visualization/
│   └── regression_plotter.py # Plotting
│
examples/
└── linear_regression_example.py # Example usage
```

---

## ⚙️ How It Works

The gradient descent algorithm minimizes a given objective function by iteratively updating the parameters in the direction of the negative gradient:

```
θ = θ - learning_rate * gradient
```

At each iteration, the gradient is computed numerically using the **central difference method**.

In this project, gradient descent is applied to a **linear regression problem**, where the goal is to find the straight line that best fits a set of data points by optimizing the slope and the intercept.

The process starts from an initial guess of the parameters (slope and intercept).  
At each iteration, the model predicts output values using the current parameters, based on the equation:

```
y = slope * x + intercept
```

The difference between the predicted and actual values is measured using the **mean squared error (MSE)**.

```
MSE = (1 / N) * Σ (y_predicted - y_actual)²
```

The parameters are then updated iteratively using the gradient descent algorithm in order to minimize this error.

---

## ▶️ Usage

Run the linear regression example with:

```bash
python -m examples.linear_regression_example
```

---

## 📊 Example

The example runs gradient descent on a small dataset and:

- fits a regression line to the data
- shows intermediate optimization steps
- visualizes the evolution of the fitted line
- prints the optimized parameters and number of iterations

---

## 🧱 Technologies

- Python
- NumPy
- Matplotlib

---

## ⚡ Possible Extensions

- Support for multi-dimensional regression
- Analytical gradient implementation
- Additional optimization algorithms
- Configurable logging and visualization options

