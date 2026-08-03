# Algorithm 1 from the paper:
# Converts any Boolean truth table into a ReLU-based neural network
# using the "sum of corner functions" construction (Section 4)


def relu(x):
    # Standard ReLU: pass positive values, block negatives
    if x > 0:
        return x
    else:
        return 0


def create_corner_neuron(corner):
    # Definition 5: builds one neuron for a given active corner
    # Weight is +1 if that bit should be 1, -1 if it should be 0
    # Bias is set so the neuron fires only at its own corner
    weights = []
    zeros = 0

    for bit in corner:
        if bit == 1:
            weights.append(1)
        else:
            weights.append(-1)
            zeros = zeros + 1

    k = len(corner)
    bias = 1 - k + zeros

    return {"weights": weights, "bias": bias}


def boolean_to_nn(truth_table):
    # Algorithm 1: one hidden layer per output bit
    # Each layer contains one neuron per active corner of that output bit
    input_size = len(next(iter(truth_table.keys())))
    output_size = len(next(iter(truth_table.values())))

    hidden_layers = []

    for output_bit in range(output_size):

        # Collect all input combinations where this output bit is 1
        active_corners = []
        for inputs, outputs in truth_table.items():
            if outputs[output_bit] == 1:
                active_corners.append(inputs)

        # Build one neuron per active corner
        layer = []
        for corner in active_corners:
            neuron = create_corner_neuron(corner)
            layer.append(neuron)

        hidden_layers.append(layer)

    return {"input_size": input_size, "output_size": output_size, "hidden_layers": hidden_layers}


def evaluate_neuron(neuron, inputs):
    # Compute weighted sum + bias, then apply ReLU
    total = neuron["bias"]

    for i in range(len(neuron["weights"])):
        total = total + neuron["weights"][i] * inputs[i]

    return relu(total)


def predict(network, inputs):
    # Run a forward pass: sum all neuron outputs in each layer
    # Each layer's sum is one output bit
    outputs = []

    for layer in network["hidden_layers"]:
        total = 0

        for neuron in layer:
            total = total + evaluate_neuron(neuron, inputs)

        outputs.append(total)

    return tuple(outputs)
