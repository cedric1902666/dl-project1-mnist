from .op import *
import pickle


def _build_mlp_layers(size_list, act_func, lambda_list=None, dropout_p=0.0):
    layers = []
    for i in range(len(size_list) - 1):
        layer = Linear(in_dim=size_list[i], out_dim=size_list[i + 1])
        if lambda_list is not None:
            layer.weight_decay = True
            layer.weight_decay_lambda = lambda_list[i]
        if act_func == 'Logistic':
            raise NotImplementedError
        elif act_func == 'ReLU':
            layer_f = ReLU()
        layers.append(layer)
        if i < len(size_list) - 2:
            layers.append(layer_f)
            if dropout_p > 0:
                layers.append(Dropout(p=dropout_p))
    return layers


class Model_MLP(Layer):
    """
    A model with linear layers. We provied you with this example about a structure of a model.
    """
    def __init__(self, size_list=None, act_func=None, lambda_list=None, dropout_p=0.0):
        self.size_list = size_list
        self.act_func = act_func
        self.dropout_p = dropout_p
        self.layers = []

        if size_list is not None and act_func is not None:
            self.layers = _build_mlp_layers(size_list, act_func, lambda_list, dropout_p)

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        assert self.size_list is not None and self.act_func is not None, 'Model has not initialized yet. Use model.load_model to load a model or create a new model with size_list and act_func offered.'
        outputs = X
        for layer in self.layers:
            outputs = layer(outputs)
        return outputs

    def backward(self, loss_grad):
        grads = loss_grad
        for layer in reversed(self.layers):
            grads = layer.backward(grads)
        return grads

    def train(self):
        for layer in self.layers:
            if isinstance(layer, Dropout):
                layer.training = True

    def eval(self):
        for layer in self.layers:
            if isinstance(layer, Dropout):
                layer.training = False

    def load_model(self, param_list):
        with open(param_list, 'rb') as f:
            param_list = pickle.load(f)
        self.size_list = param_list[0]
        self.act_func = param_list[1]
        if isinstance(param_list[2], float):
            self.dropout_p = param_list[2]
            param_start = 3
        else:
            self.dropout_p = 0.0
            param_start = 2

        self.layers = _build_mlp_layers(self.size_list, self.act_func, dropout_p=self.dropout_p)
        linear_layers = [layer for layer in self.layers if isinstance(layer, Linear)]
        for i, layer in enumerate(linear_layers):
            param = param_list[param_start + i]
            layer.W = param['W']
            layer.b = param['b']
            layer.params['W'] = layer.W
            layer.params['b'] = layer.b
            layer.weight_decay = param['weight_decay']
            layer.weight_decay_lambda = param['lambda']
        
    def save_model(self, save_path):
        param_list = [self.size_list, self.act_func, self.dropout_p]
        for layer in self.layers:
            if layer.optimizable:
                param_list.append({'W' : layer.params['W'], 'b' : layer.params['b'], 'weight_decay' : layer.weight_decay, 'lambda' : layer.weight_decay_lambda})
        
        with open(save_path, 'wb') as f:
            pickle.dump(param_list, f)


def _build_cnn_layers(lambda_list=None, dropout_p=0.0):
    # 28x28 -> conv5 -> 24x24 -> pool -> 12x12 -> conv5 -> 8x8 -> pool -> 4x4 -> fc10
    conv1 = conv2D(1, 16, 5, stride=1, padding=0)
    conv2 = conv2D(16, 32, 5, stride=1, padding=0)
    fc = Linear(32 * 4 * 4, 10)

    if lambda_list is not None:
        conv1.weight_decay = True
        conv1.weight_decay_lambda = lambda_list[0]
        conv2.weight_decay = True
        conv2.weight_decay_lambda = lambda_list[1]
        fc.weight_decay = True
        fc.weight_decay_lambda = lambda_list[2]

    layers = [conv1, ReLU(), MaxPool2D(2, 2), conv2, ReLU(), MaxPool2D(2, 2), Flatten()]
    if dropout_p > 0:
        layers.append(Dropout(p=dropout_p))
    layers.append(fc)
    return layers


class Model_CNN(Layer):
    """
    A model with conv2D layers. Implement it using the operators you have written in op.py
    """
    def __init__(self, lambda_list=None, dropout_p=0.0):
        self.dropout_p = dropout_p
        self.layers = _build_cnn_layers(lambda_list, dropout_p)

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        if X.ndim == 2:
            X = X.reshape(X.shape[0], 1, 28, 28)
        outputs = X
        for layer in self.layers:
            outputs = layer(outputs)
        return outputs

    def backward(self, loss_grad):
        grads = loss_grad
        for layer in reversed(self.layers):
            grads = layer.backward(grads)
        return grads

    def train(self):
        for layer in self.layers:
            if isinstance(layer, Dropout):
                layer.training = True

    def eval(self):
        for layer in self.layers:
            if isinstance(layer, Dropout):
                layer.training = False
    
    def load_model(self, param_list):
        with open(param_list, 'rb') as f:
            param_list = pickle.load(f)
        self.dropout_p = param_list[0] if isinstance(param_list[0], float) else 0.0
        self.layers = _build_cnn_layers(dropout_p=self.dropout_p)
        idx = 1
        for layer in self.layers:
            if layer.optimizable:
                layer.W = param_list[idx]['W']
                if 'b' in param_list[idx]:
                    layer.b = param_list[idx]['b']
                layer.params['W'] = layer.W
                layer.params['b'] = layer.b
                layer.weight_decay = param_list[idx]['weight_decay']
                layer.weight_decay_lambda = param_list[idx]['lambda']
                idx += 1
        
    def save_model(self, save_path):
        param_list = [self.dropout_p]
        for layer in self.layers:
            if layer.optimizable:
                param_list.append({'W' : layer.params['W'], 'b' : layer.params['b'], 'weight_decay' : layer.weight_decay, 'lambda' : layer.weight_decay_lambda})
        
        with open(save_path, 'wb') as f:
            pickle.dump(param_list, f)
