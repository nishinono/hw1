import numpy as np


def sigmoid(x):
    return 1 / (1 + np.exp(-1 * x))


def d_sigmoid(x):
    s = sigmoid(x)
    return s * (1 - s)


def mean_square_loss(s, y):
    return np.sum(np.square(s - y) / 2)


def d_mean_square_loss(s, y):
    return s - y


def forward(W1, W2, b1, b2, X, y):
    # X: (N, D)
    # W1: (D, H), b1: (H,)
    y1 = np.matmul(X, W1) + b1        # (N, H)
    z1 = sigmoid(y1)                  # (N, H)

    # W2: (H, C), b2: (C,)
    y2 = np.matmul(z1, W2) + b2       # (N, C)
    z2 = sigmoid(y2)                  # (N, C)

    loss = mean_square_loss(z2, y)    # scalar
    return y1, z1, y2, z2, loss


def backward_update(epochs, lr=0.01, hidden_dim=3):
    X = np.array([[0.2, 0.8], [0.7, 0.1]])
    y = np.array([[0, 1], [1, 0]])    # y: (N, O)

    # ====== 由 X 和 y 推 shape ======
    B, D = X.shape            # batch size, input dim
    Ny, O = y.shape           # output dim

    H = int(hidden_dim)       # 隐藏层宽度
    # =================================

    # 参数初始化：全部用 shape 推导
    W1 = np.random.randn(D,H)  # (D, H)
    W2 = np.random.randn(H,O)  # (H, O)
    b1 = np.zeros((H,) )                   # (H,)
    b2 = np.zeros((O,))                   # (C,)

    # 先进行一次前向传播
    y1, z1, y2, z2, loss = forward(W1, W2, b1, b2, X, y)

    for i in range(epochs):
        # ds2: (N, C)
        ds2 = d_mean_square_loss(z2, y) * d_sigmoid(y2)

        # dW2: (H, C), db2: (C,)
        dW2 = np.matmul(z1.T, ds2)
        db2 = np.sum(ds2, axis=0)

        # dx: (N, H)
        dx = np.matmul(ds2, W2.T)

        # ds1: (N, H)
        ds1 = d_sigmoid(y1) * dx

        # dW1: (D, H), db1: (H,)
        dW1 = np.matmul(X.T, ds1)
        db1 = np.sum(ds1, axis=0)

        # 参数更新（shape 自动一致）
        W1 -= lr * dW1
        b1 -= lr * db1
        W2 -= lr * dW2
        b2 -= lr * db2

        y1, z1, y2, z2, loss = forward(W1, W2, b1, b2, X, y)

