'''
Plotting functions for the regression model.
'''
import matplotlib.pyplot as plt

def plot_residuals(residuals, y_pred):
    plt.scatter(y_pred, residuals)
    plt.axhline(y=0, linestyle="--")
    plt.xlabel("Fitted values")
    plt.ylabel("Residuals")
    plt.title("Residuals vs. Fitted Values")
    plt.show()

def plot_predictions(y_act, y_pred):
    plt.scatter(y_act, y_pred)
    min_val = min(y_act.min(), y_pred.min())
    max_val = max(y_act.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], "--")
    plt.xlabel("Actual prices")
    plt.ylabel("Predicted prices")
    plt.title("Actual vs. Predicted Housing Prices")
    plt.show()