from src.gradient_descent_algo import GradientDescentAlgo

# Examples
X = [1, 2, 3]
# Labels
Y = [2, 4, 6]

def f(parameters):
    loss = 0.0
    N = len(X)

    for example in range(N):
        prediction = parameters[0] * X[example] + parameters[1]
        loss += (prediction - Y[example])**2

    return loss / N

# Starting coefficients
parameters = [0.0, 0.0]

gd = GradientDescentAlgo(f, parameters, learning_rate=0.01)
#gradient = gd._compute_gradient()
#print("Gradient: ", gradient)


gd.optimize()
print(f"Optimized value = {list(map("{:.04f}".format, gd.parameters))})")