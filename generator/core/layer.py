from neuron import create_neuron, feed_forward_neuron, backpropagation_neuron, backpropagation_neuron_hidden
from save import save_layer, load_layer

def error_output(neuron, expected):
    error = []
    for i in range(len(neuron.weight)):
        error.append(neuron.value - expected)
    return error

def error_hidden(layer, previous_layer, previous_errors):
    errors = []
    for i in range(len(layer)):
        error = 0
        for k in range(len(previous_layer)):
            error += previous_errors[k] * previous_layer[k].weight[i]
        errors.append(error)
    return errors

def backpropagation_layer(layer, learning_rate, output, input):
    error = []
    for i in range(len(layer)):
        error.append(backpropagation_neuron(layer[i], learning_rate, output, input))
    return error

def backpropagation_layer_hidden(layer, learning_rate, errors, input):
    for i in range(len(layer)):
        backpropagation_neuron_hidden(layer[i], learning_rate, errors[i], input)

def feed_forward_layer(layer, input):
    for i in range(len(layer)):
        feed_forward_neuron(layer[i], input)

def create_layer(size, input_size, filename='layer_model.pkl'):
    layer = []
    for i in range(size):
        layer.append(create_neuron(input_size))
    save_layer(layer, filename)
    return layer

def test_layer(dataset):
    layer_hidden = load_layer('hidden.pkl')
    layer_output = load_layer('output.pkl')
    for j in range(len(dataset)):
        feed_forward_layer(layer_hidden, [dataset[j][0], dataset[j][1]])
        output = []
        for i in range(len(layer_hidden)):
            output.append(layer_hidden[i].value)
        feed_forward_layer(layer_output, output)
        print("output = ", layer_output[0].value, " | expected = ", dataset[j][2])


def train_layer(dataset, epoch):
    layer_hidden = load_layer('hidden.pkl')
    layer_output = load_layer('output.pkl')
    for e in range(epoch):
        for j in range(len(dataset)):
            feed_forward_layer(layer_hidden, [dataset[j][0], dataset[j][1]])
            output = []
            for i in range(len(layer_hidden)):
                output.append(layer_hidden[i].value)
            feed_forward_layer(layer_output, output)
            output_errors = backpropagation_layer(layer_output, 0.5, dataset[j][2], output)
            hidden_errors = error_hidden(layer_hidden, layer_output, output_errors)
            backpropagation_layer_hidden(layer_hidden, 0.5, hidden_errors, [dataset[j][0], dataset[j][1]])
        save_layer(layer_hidden, 'hidden.pkl')
        save_layer(layer_output, 'output.pkl')
