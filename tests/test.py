from src.gradient_descent_algo import GradientDescentAlgo


theta = [0, 6]

def f(theta):
    return (theta[0] - theta[1])**2


gd = GradientDescentAlgo(f, theta, learning_rate=0.1)
gradient = gd._compute_gradient()
print("Gradient: ", gradient)


gd.optimize()
print(f"Optimized value = {list(map("{:.04f}".format, gd.theta))})")