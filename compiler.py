def relu(x):
    return max(x,0)


def create_corner_neuron(corner):
    weights = []
    zeros = 0

    for bit in corner:
        if bit == 1:
            weights.append(1)
        else:
            weights.append(-1)
            zeros += 1

    k = len(corner)
    bias = 1 - k + zeros

    return {"weights": weights, "bias": bias}


def boolean_to_nn(truth_table):
    input_size = len(next(iter(truth_table.keys())))
    output_size = len(next(iter(truth_table.values())))

    hidden_layers = []

    for output_bit in range(output_size):

        active_corners = []

        for inputs, outputs in truth_table.items():
            if outputs[output_bit] == 1:
                active_corners.append(inputs)

        layer = []

        for corner in active_corners:
            neuron = create_corner_neuron(corner)
            layer.append(neuron)

        hidden_layers.append(layer)

    return {"input_size": input_size, "output_size": output_size, "hidden_layers": hidden_layers}


def evaluate_neuron(neuron, inputs):
    total = neuron["bias"]

    for i in range(len(neuron["weights"])):
        total += neuron["weights"][i] * inputs[i]

    return relu(total)


def predict(network, inputs):
    outputs = []

    for layer in network["hidden_layers"]:
        total = 0

        for neuron in layer:
            total += evaluate_neuron(neuron, inputs)

        outputs.append(total)

    return tuple(outputs)

def xor_nn(x1, x2):
    return relu(x1 - x2) + relu(x2 - x1)