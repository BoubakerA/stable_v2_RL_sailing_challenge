import torch
import IPython
import numpy as np
from torch import nn
from sklearn.utils import gen_batches
from sklearn.base import BaseEstimator

class FCNet(nn.Module):
  """
  Define the Neural network with the __init__ and forward method.
  It should define a fully connected
  neural network with prescribed input size, hidden size and output size
  """
  def __init__(self, input_size, hidden_size, output_size) -> None:
    super().__init__()
    self.linear_relu_stack = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size),
        )

  def forward(self, x):
      return self.linear_relu_stack(x)


class NN(BaseEstimator):
  """
  A sklearn-like class for the neural net
  """
  def __init__(self, n_iterations, input_size, hidden_size, output_size, alpha, seed, batch_size,
              device="cpu") -> None:
    """
    Initialize the sklearn class:
    - Record the input parameters using
    self.parameter = parameter
    - Initialize the neural network model and record it in self.model
    - Initialize the Adam optimizer and record it in self.optimizer
    """

    super().__init__()
    self.n_iterations = n_iterations
    self.alpha = alpha
    self.input_size = input_size
    self.hidden_size = hidden_size
    self.output_size = output_size
    self.seed = seed
    self.batch_size = batch_size
    self.device = device
    model = FCNet(input_size, hidden_size, output_size)
    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
    self.model = model.to(device)
    optimizer = torch.optim.Adam(self.model.parameters(), lr=alpha)
    self.optimizer = optimizer
    self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                      optimizer, mode='min', factor=0.5, patience=500)


  def partial_fit(self, X, Y):
    """Update parameters
    - Convert numpy input data to torch
    - Define the loss
    - Find the gradient via automatic differentiation
    - Perform a gradient update of the parameters

    Parameters
    ----------
    X: np array of size (n, ds + da)
      state-action pairs
    Y: np array of size (n, 1)
      Estimate of the state action value function
    """
    self.model.train()
    Xs = X[:, :-1]
    Xa = X[:, -1]
    

    Xs = torch.from_numpy(Xs.copy()).to(torch.float).to(self.device)
    Xa = torch.from_numpy(Xa.copy()).to(torch.int).to(self.device)
    Y = torch.from_numpy(Y.copy()).to(torch.float).to(self.device)

    loss = ((self.model(Xs)[torch.arange(len(Xs)), Xa] - Y) ** 2).mean()
    # loss = ((self.model(Xs)[torch.arange(len(Xs)), Xa] - Y) ** 2).sum() / len(Xs)
    # print(f"========== loss: {loss}")
    loss.backward()
    self.optimizer.step()
    self.scheduler.step(loss.item())
    self.optimizer.zero_grad()


  def fit(self, X, Y):
    """Applies n_iterations steps of gradient using function grad_step.
    At each iteration, all samples are shuffled and split into batches of size
    `batch_size`.
    The gradient steps are performed on each batch of data sequentially
    """
    idx_samples = np.arange(len(X))
    for _ in range(self.n_iterations):
      np.random.shuffle(idx_samples)
      for batch_slice in gen_batches(len(X), self.batch_size):
        Xb, Yb = X[idx_samples[batch_slice]].copy(), Y[idx_samples[batch_slice]].copy()
        self.partial_fit(Xb, Yb)

  def predict(self, X):
    """Use the fitted parameter to predict q(s, a)
    - Convert input data to Torch
    - Apply the model
    - Convert the output to numpy

    Parameters
    ---------
    X: np array of shape (n, ds)
    Return
    ------
    qSA: np array of shape (n,da)
      qSA[i] is an estimate of q(s_i) for all actions
    """

    with torch.no_grad():
      X = torch.from_numpy(X.copy()).to(torch.float).to(self.device)
      y = self.model(X)
    return y.cpu().numpy()  
