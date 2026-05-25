from abc import abstractmethod
import numpy as np

class Layer():
    def __init__(self) -> None:
        self.optimizable = True
    
    @abstractmethod
    def forward():
        pass

    @abstractmethod
    def backward():
        pass


class Linear(Layer):
    """
    The linear layer for a neural network. You need to implement the forward function and the backward function.
    """
    def __init__(self, in_dim, out_dim, initialize_method=np.random.normal, weight_decay=False, weight_decay_lambda=1e-8) -> None:
        super().__init__()
        scale = np.sqrt(2.0 / in_dim)
        self.W = initialize_method(size=(in_dim, out_dim)) * scale
        self.b = np.zeros((1, out_dim))
        self.grads = {'W' : None, 'b' : None}
        self.input = None

        self.params = {'W' : self.W, 'b' : self.b}

        self.weight_decay = weight_decay
        self.weight_decay_lambda = weight_decay_lambda
            
    
    def __call__(self, X) -> np.ndarray:
        return self.forward(X)

    def forward(self, X):
        """
        input: [batch_size, in_dim]
        out: [batch_size, out_dim]
        """
        self.input = X
        return X @ self.W + self.b

    def backward(self, grad : np.ndarray):
        """
        input: [batch_size, out_dim] the grad passed by the next layer.
        output: [batch_size, in_dim] the grad to be passed to the previous layer.
        This function also calculates the grads for W and b.
        """
        self.grads['W'] = self.input.T @ grad
        self.grads['b'] = np.sum(grad, axis=0, keepdims=True)
        return grad @ self.W.T
    
    def clear_grad(self):
        self.grads = {'W' : None, 'b' : None}

class conv2D(Layer):
    """
    The 2D convolutional layer. Try to implement it on your own.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, initialize_method=np.random.normal, weight_decay=False, weight_decay_lambda=1e-8) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        if isinstance(kernel_size, int):
            self.kernel_size = (kernel_size, kernel_size)
        else:
            self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        kH, kW = self.kernel_size
        self.W = initialize_method(size=(1, out_channels, in_channels, kH, kW)) * 0.01
        self.b = np.zeros((1, out_channels, 1, 1))
        self.grads = {'W': None, 'b': None}
        self.input = None
        self.params = {'W': self.W, 'b': self.b}
        self.weight_decay = weight_decay
        self.weight_decay_lambda = weight_decay_lambda

    def __call__(self, X) -> np.ndarray:
        return self.forward(X)
    
    def forward(self, X):
        """
        input X: [batch, channels, H, W]
        W : [1, out, in, k, k]
        no padding
        """
        self.input = X
        batch, _, H, W = X.shape
        kH, kW = self.kernel_size
        out_H = (H - kH) // self.stride + 1
        out_W = (W - kW) // self.stride + 1
        output = np.zeros((batch, self.out_channels, out_H, out_W), dtype=X.dtype)

        for b in range(batch):
            for oc in range(self.out_channels):
                for i in range(out_H):
                    for j in range(out_W):
                        h_start = i * self.stride
                        w_start = j * self.stride
                        patch = X[b, :, h_start:h_start + kH, w_start:w_start + kW]
                        output[b, oc, i, j] = np.sum(patch * self.W[0, oc]) + self.b[0, oc, 0, 0]
        return output

    def backward(self, grads):
        """
        grads : [batch_size, out_channel, new_H, new_W]
        """
        batch, out_c, out_H, out_W = grads.shape
        kH, kW = self.kernel_size
        grad_input = np.zeros_like(self.input)
        grad_W = np.zeros_like(self.W)
        grad_b = np.zeros_like(self.b)

        for b in range(batch):
            for oc in range(out_c):
                for i in range(out_H):
                    for j in range(out_W):
                        h_start = i * self.stride
                        w_start = j * self.stride
                        patch = self.input[b, :, h_start:h_start + kH, w_start:w_start + kW]
                        g = grads[b, oc, i, j]
                        grad_W[0, oc] += patch * g
                        grad_b[0, oc, 0, 0] += g
                        grad_input[b, :, h_start:h_start + kH, w_start:w_start + kW] += self.W[0, oc] * g

        self.grads['W'] = grad_W
        self.grads['b'] = grad_b
        return grad_input
    
    def clear_grad(self):
        self.grads = {'W' : None, 'b' : None}


class MaxPool2D(Layer):
    def __init__(self, pool_size=2, stride=2) -> None:
        super().__init__()
        self.pool_size = pool_size
        self.stride = stride
        self.input = None
        self.max_mask = None
        self.optimizable = False

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        self.input = X
        batch, channels, H, W = X.shape
        out_H = (H - self.pool_size) // self.stride + 1
        out_W = (W - self.pool_size) // self.stride + 1
        output = np.zeros((batch, channels, out_H, out_W), dtype=X.dtype)
        self.max_mask = np.zeros_like(X)

        for b in range(batch):
            for c in range(channels):
                for i in range(out_H):
                    for j in range(out_W):
                        h0 = i * self.stride
                        w0 = j * self.stride
                        window = X[b, c, h0:h0 + self.pool_size, w0:w0 + self.pool_size]
                        output[b, c, i, j] = np.max(window)
                        flat_idx = np.argmax(window)
                        fh, fw = divmod(flat_idx, self.pool_size)
                        self.max_mask[b, c, h0 + fh, w0 + fw] = 1.0
        return output

    def backward(self, grads):
        batch, channels, out_H, out_W = grads.shape
        grad_input = np.zeros_like(self.input)
        for b in range(batch):
            for c in range(channels):
                for i in range(out_H):
                    for j in range(out_W):
                        h0 = i * self.stride
                        w0 = j * self.stride
                        for fh in range(self.pool_size):
                            for fw in range(self.pool_size):
                                if self.max_mask[b, c, h0 + fh, w0 + fw]:
                                    grad_input[b, c, h0 + fh, w0 + fw] += grads[b, c, i, j]
        return grad_input


class Flatten(Layer):
    def __init__(self) -> None:
        super().__init__()
        self.input_shape = None
        self.optimizable = False

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        self.input_shape = X.shape
        return X.reshape(X.shape[0], -1)

    def backward(self, grads):
        return grads.reshape(self.input_shape)


class Dropout(Layer):
    def __init__(self, p=0.5) -> None:
        super().__init__()
        self.p = p
        self.mask = None
        self.training = True
        self.optimizable = False

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        if self.training and self.p > 0:
            self.mask = (np.random.rand(*X.shape) > self.p).astype(X.dtype) / (1.0 - self.p)
            return X * self.mask
        return X

    def backward(self, grads):
        if self.training and self.p > 0:
            return grads * self.mask
        return grads
        
class ReLU(Layer):
    """
    An activation layer.
    """
    def __init__(self) -> None:
        super().__init__()
        self.input = None

        self.optimizable =False

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        self.input = X
        output = np.where(X<0, 0, X)
        return output
    
    def backward(self, grads):
        assert self.input.shape == grads.shape
        output = np.where(self.input < 0, 0, grads)
        return output

class MultiCrossEntropyLoss(Layer):
    """
    A multi-cross-entropy loss layer, with Softmax layer in it, which could be cancelled by method cancel_softmax
    """
    def __init__(self, model = None, max_classes = 10) -> None:
        self.model = model
        self.max_classes = max_classes
        self.has_softmax = True
        self.predicts = None
        self.labels = None
        self.grads = None
        self.optimizable = False

    def __call__(self, predicts, labels):
        return self.forward(predicts, labels)
    
    def forward(self, predicts, labels):
        """
        predicts: [batch_size, D]
        labels : [batch_size, ]
        This function generates the loss.
        """
        self.predicts = predicts
        self.labels = labels.astype(int)
        batch_size = predicts.shape[0]

        if self.has_softmax:
            probs = softmax(predicts)
        else:
            probs = predicts

        selected = probs[np.arange(batch_size), self.labels]
        loss = -np.log(np.clip(selected, 1e-12, 1.0))
        return float(np.mean(loss))
    
    def backward(self):
        batch_size = self.predicts.shape[0]
        if self.has_softmax:
            probs = softmax(self.predicts)
            grads = probs.copy()
            grads[np.arange(batch_size), self.labels] -= 1.0
            self.grads = grads / batch_size
        else:
            one_hot = np.zeros_like(self.predicts)
            one_hot[np.arange(batch_size), self.labels] = 1.0
            self.grads = (self.predicts - one_hot) / batch_size
        self.model.backward(self.grads)

    def cancel_soft_max(self):
        self.has_softmax = False
        return self
    
class L2Regularization(Layer):
    """
    L2 Reg can act as weight decay that can be implemented in class Linear.
    """
    pass
       
def softmax(X):
    x_max = np.max(X, axis=1, keepdims=True)
    x_exp = np.exp(X - x_max)
    partition = np.sum(x_exp, axis=1, keepdims=True)
    return x_exp / partition
