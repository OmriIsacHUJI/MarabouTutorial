import onnx
import onnxruntime as ort
import numpy as np
from math import prod


# ============================================================
# Constants
# ============================================================

EPSILON = 0.001
ONNX_PATH = "resources/mnist2x10.onnx"
INPUT_PATH = "resources/image1.npy"

VNNLIB_PATH = f"property_epsilon_{EPSILON}.vnnlib"


# ============================================================
# VNN-LIB helper functions
# ============================================================

def create_declarations(num_of_inputs: int, num_of_outputs: int):
    """
    Create VNN-LIB declarations for all input and output variables.
    """
    declarations = []

    for i in range(num_of_inputs):
        declarations.append(f"(declare-const X_{i} Real)")

    for i in range(num_of_outputs):
        declarations.append(f"(declare-const Y_{i} Real)")

    return declarations


def create_input_upper_bound(i: int, v: float):
    """
    Create the VNN-LIB constraint:
        X_i <= v
    """
    return f"(assert (<= X_{i} {v}))"


def create_input_lower_bound(i: int, v: float):
    """
    Create the VNN-LIB constraint:
        X_i >= v
    """
    return f"(assert (>= X_{i} {v}))"


def create_robustness_output_property(
    true_classification_index: int,
    num_of_outputs: int
):
    """
    Create the output constraints for a classification robustness property.

    TODO:
    Implement this function as part of the tutorial.

    The property should describe an adversarial output, i.e., a case in
    which some class has an output score greater than the true class score.
    """
    pass


# ============================================================
# ONNX helper functions
# ============================================================

def get_tensor_size(value_info):
    """
    Return the number of scalar elements represented by an ONNX tensor.

    This tutorial assumes that all tensor dimensions are statically known.
    """
    shape = value_info.type.tensor_type.shape
    dimensions = []
    for dim in shape.dim:
        if dim.dim_param == "batch_size":
            continue
        if not dim.HasField("dim_value"):
            raise ValueError(
                f"Tensor '{value_info.name}' has a dynamic dimension. "
                "This tutorial expects statically sized inputs and outputs."
            )

        dimensions.append(dim.dim_value)

    return prod(dimensions)


def get_network_input_output_sizes(model: onnx.ModelProto):
    """
    Extract the total number of scalar inputs and outputs from an ONNX model.
    """

    # Initializers contain network parameters and should not be treated
    # as user-provided network inputs.
    initializer_names = {
        initializer.name for initializer in model.graph.initializer
    }

    network_inputs = [
        value_info
        for value_info in model.graph.input
        if value_info.name not in initializer_names
    ]

    num_of_inputs = sum(
        get_tensor_size(value_info)
        for value_info in network_inputs
    )

    num_of_outputs = sum(
        get_tensor_size(value_info)
        for value_info in model.graph.output
    )

    return num_of_inputs, num_of_outputs


def get_true_classification(
    onnx_path: str,
    example_input: np.ndarray
):
    """
    Run the ONNX network on the example input and return its predicted class.

    This tutorial assumes:
      - exactly one network input tensor;
      - the first network output contains the class scores/logits;
      - the predicted class is the index of the maximal output value.
    """
    session = ort.InferenceSession(onnx_path)

    if len(session.get_inputs()) != 1:
        raise ValueError(
            "This tutorial expects an ONNX network with exactly one input tensor."
        )

    input_info = session.get_inputs()[0]
    input_name = input_info.name
    expected_shape = input_info.shape

    # Reshape the example input to the shape expected by the ONNX network.
    # A single dynamic dimension, such as a batch dimension, is supported.
    concrete_shape = [
        dim if isinstance(dim, int) and dim > 0 else -1
        for dim in expected_shape
    ]

    if concrete_shape.count(-1) > 1:
        network_input = example_input
    else:
        network_input = example_input.reshape(concrete_shape)

    network_input = network_input.astype(np.float32)

    outputs = session.run(None, {input_name: network_input})

    if len(outputs) == 0:
        raise ValueError("The ONNX network produced no outputs.")

    class_scores = np.asarray(outputs[0]).reshape(-1)

    if class_scores.size == 0:
        raise ValueError("The ONNX network produced an empty output tensor.")

    return int(np.argmax(class_scores))


# ============================================================
# Main
# ============================================================

def main():
    # Load the neural network.
    model = onnx.load(ONNX_PATH)

    # Determine how many scalar input and output variables the network has.
    num_of_inputs, num_of_outputs = get_network_input_output_sizes(model)

    print(f"Number of inputs:  {num_of_inputs}")
    print(f"Number of outputs: {num_of_outputs}")

    # Load an example input tensor.
    example_input = np.load(INPUT_PATH)

    if example_input.size != num_of_inputs:
        raise ValueError(
            f"The example input contains {example_input.size} values, "
            f"but the network expects {num_of_inputs} inputs."
        )

    # Run the ONNX network on the example and extract its predicted class.
    true_classification_index = get_true_classification(
        ONNX_PATH,
        example_input
    )

    print(f"True classification index: {true_classification_index}")

    # Flatten the tensor so its values correspond to
    # X_0, X_1, ..., X_(num_of_inputs - 1).
    example_input = example_input.flatten()

    # Start constructing the VNN-LIB property with the variable declarations.
    vnnlib = create_declarations(
        num_of_inputs=num_of_inputs,
        num_of_outputs=num_of_outputs
    )

   # TODO add input property here

    vnnlib.append( create_robustness_output_property(
            true_classification_index,
            num_of_outputs
        )
    )

    # ========================================================
    # YOUR TURN:
    #
    # Construct a local adversarial robustness property around
    # the example input loaded above.
    #
    # For each network input X_i, use:
    #
    #     create_input_lower_bound(...)
    #     create_input_upper_bound(...)
    #
    # to constrain X_i to an epsilon-sized neighborhood around
    # example_input[i].
    #
    # Then, use:
    #     create_robustness_output_property(
    #         true_classification_index,
    #         num_of_outputs
    #     )
    #
    # HINT Disjucntion in VNNLIB is defined by:
    #       (assert (or (PHI_1) ... (PHI_N) ))
    #
    # to describe an adversarial output in which the network
    # no longer preserves the original classification.
    #
    # Append all generated constraints to 'vnnlib'.
    # ========================================================

    # Write the completed VNN-LIB property to a file.
    with open(VNNLIB_PATH, "w") as file:
        file.write("\n".join(vnnlib))
        file.write("\n")

    print(f"VNN-LIB property written to: {VNNLIB_PATH}")

if __name__ == "__main__":
    main()
