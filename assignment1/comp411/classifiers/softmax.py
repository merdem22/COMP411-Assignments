from builtins import range
import numpy as np
from random import shuffle
from past.builtins import xrange


def softmax_loss_naive(W, X, y, reg_l2, reg_l1 = 0):
    """
    Softmax loss function, naive implementation (with loops)

    Inputs have dimension D, there are C classes, and we operate on minibatches
    of N examples.

    Inputs:
    - W: A numpy array of shape (D, C) containing weights.
    - X: A numpy array of shape (N, D) containing a minibatch of data.
    - y: A numpy array of shape (N,) containing training labels; y[i] = c means
      that X[i] has label c, where 0 <= c < C.
    - reg_l2: (float) regularization strength for L2 regularization
    - reg_l1: (float) default: 0. regularization strength for L1 regularization 
                to be used in Elastic Net Reg. if supplied, this function uses Elastic
                Net Regularization.

    Returns a tuple of:
    - loss as single float
    - gradient with respect to weights W; an array of same shape as W
    """
    # Initialize the loss and gradient to zero.
    loss = 0.0
    dW = np.zeros_like(W)
    
    if reg_l1 == 0.:
        regtype = 'L2'
    else:
        regtype = 'ElasticNet'

     ##############################################################################
    # TODO: Compute the softmax loss and its gradient using explicit loops.       #
    # Store the loss in loss and the gradient in dW. Rather that first computing  #
    # the loss and then computing the derivative, it may be simpler to compute    #
    # the derivative at the same time that the loss is being computed.            #
    # If you are not careful here, it is easy to run into numeric instability.    #
    # Don't forget the regularization! If regtype is set as 'L2' just implement   #
    # L2 Regularization else implement both L2 and L1.                            #                                              ###############################################################################
    # *****START OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****

    N = X.shape[0]
    C = W.shape[1]

    for i in range(N):
      scores = X[i] @ W
      scores = scores - np.max(scores)
      exp = np.exp(scores)
      probs = exp / np.sum(exp)
      loss -= np.log(probs[y[i]])
      
      for c in range(C):
        if c == y[i]:
          dW[: ,c] += (probs[c] - 1) * X[i]
        else:
          dW[: ,c] += (probs[c] * X[i])

    loss = loss/N + reg_l1 * np.sum(np.abs(W)) + reg_l2 * np.sum(W**2)
    dW = dW/N + reg_l1 + 2 * reg_l2 * W

    # *****END OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****

    return loss, dW

def softmax_loss_vectorized(W, X, y, reg_l2, reg_l1 = 0):
    """
    Softmax loss function, vectorized version.

    Inputs and outputs are the same as softmax_loss_naive.
    """
    # Initialize the loss and gradient to zero.
    loss = 0.0
    dW = np.zeros_like(W)
    
    if reg_l1 == 0:
        regtype = 'L2'
    else:
        regtype = 'ElasticNet'

    #############################################################################
    # TODO:                                                                     #
    # Implement a vectorized version of the gradient for the softmax            #
    # loss, storing the result in dW. Don't forget the regularization           #
    #                                                                           #
    # Hint: Instead of computing the gradient from scratch, it may be easier    #
    # to reuse some of the intermediate values that you used to compute the     #
    # loss.                                                                     #
    #############################################################################
    # *****START OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****

    N = X.shape[0]

    scores = X @ W
    scores = scores - np.max(scores, axis=1, keepdims=True)

    exp = np.exp(scores)
    prob = exp / np.sum(exp, axis=1,keepdims=True)

    loss = - np.sum(np.log(prob[np.arange(N),y])) / N 
    reg = reg_l1 * np.sum(np.abs(W)) + reg_l2 * np.sum(W**2)
    loss += reg

    prob[np.arange(N),y] -= 1
    dW = (X.T @ prob)/N + reg_l1 + 2 * reg_l2 * W

    # *****END OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****

    return loss, dW
