import pickle

def load_neuron():
    with open('model_neuron.pkl', 'rb') as f:
        neuron_data = pickle.load(f)
    neuron = Neuron()
    neuron = neuron_data['neuron']
    return neuron

def save_neuron(neuron):
    neuron_data = {
        'neuron': neuron
    }
    with open('model_neuron.pkl', 'wb') as f:
        pickle.dump(neuron_data, f)

def load_layer(filename='model_layer.pkl'):
    with open(filename, 'rb') as f:
        layer_data = pickle.load(f)
    layer = layer_data['layer']
    return layer

def save_layer(layer, filename='model_layer.pkl'):
    layer_data = {
        'layer': layer
    }
    with open(filename, 'wb') as f:
        pickle.dump(layer_data, f)

