# Tutorial: Verification of DNNs with Marabou

Welcome to the tutorial **formal verification of deep neural networks using Marabou**.

[Marabou](https://github.com/NeuralNetworkVerification/Marabou) is a neural network verifier that can analyze properties of trained neural networks. In this tutorial, we will use Marabou to verify a simple **local adversarial robustness** properties expressed in the VNN-LIB format.

The tutorial includes instructions to:

- build Marabou from source.
- generate VNN-LIB robustness properties.
- run Marabou on these properties, experimenting with different solver configurations.
- use Marabou's proof-production functionality.

---

# 1. Building Marabou

In order to build Marabou, you will need to use a **Linux environment**, running CMake of version 3.16 or later. 
Clone the Marabou repository:

```bash
git clone https://github.com/NeuralNetworkVerification/Marabou.git
cd Marabou
```

Create a build directory and compile Marabou:

```bash
mkdir build
cd build
cmake ../
cmake --build ./
```
To enable multiprocess build with *N* processes, you can also run:

```
cmake --build . -j N
```

> **Note:** Building Marabou from source may take a while, depending on your machine. While the compilation is running, you are encouraged to proceed independently to **Section 2** and begin working on the VNN-LIB property-generation exercise.

After compilation, return to the repository root:

```bash
cd ..
```

The Marabou executable should now be available at:

```text
./build/Marabou
```

You can verify the installation by running:

```bash
./build/Marabou --help
```

---

# 2. Creating VNN-LIB Properties

This repository contains the following script:

```text
VNNLIB_generation.py
```

The script provides several helper functions for constructing VNN-LIB properties. Your task is to complete the missing parts of the script and use them to construct a **local adversarial robustness property** as follows: 

A. For each network input, constrain the corresponding VNN-LIB variable to an epsilon-sized neighborhood around the supplied example input:

```text
example_input[i] - EPSILON <= X_i <= example_input[i] + EPSILON
```

B. Complete the implementation of the function:

```python
create_robustness_output_property(
    true_classification_index,
    num_of_outputs
)
```

so that the generated property searches for an input whose classification differs from the original classification.

Generate several properties using different values of:

```python
EPSILON
```

Try both small and large epsilon values, with the goal of obtaining both **SAT** and **UNSAT** queries.

---

# 3. Running and Experimenting with Marabou

Run Marabou by providing the ONNX network and the generated VNN-LIB property:

```bash
./build/Marabou <network.onnx> <property.vnnlib>
```

Run Marabou on several properties with different epsilon values and compare the results.

You are also encouraged to experiment with Marabou's command-line options. In particular, try different **branching heuristics**, for example, you can add the flag:

```bash
    --branch=earliest-relu
```

or:

```bash
    --branch=polarity
```

Additional branching heurstics can be found in:

```bash
    ./build/Marabou --help
```

You can also experiment with different verbosity levels, using the flag:

```bash
--verbosity=i
```
For i being 0,1 or 2.

Try different combinations and observe their effect on solver behavior and running time.

---

# 4. Proof Production

Marabou supports proof production for **UNSAT** verification queries.

First, choose one of the properties for which Marabou returns `UNSAT` and rerun it with the `--prove-unsat` option:

```bash
./build/Marabou model.onnx property.vnnlib \
    --prove-unsat
```

Observe the output and compare it with a regular verification run.

## Producing an Alethe Proof

Marabou can also write the generated proof in the **Alethe proof format**, a proof format for SMT solvers based on SMT-LIB.

For more information about the format, see:

> Hans-Jörg Schurr, Mathias Fleury, Haniel Barbosa, and Pascal Fontaine.  
> *Alethe: Towards a Generic SMT Proof Format*. PxTP 2021.

Open:

```text
src/configuration/GlobalConfiguration.cpp
```

Find:

```cpp
const bool GlobalConfiguration::WRITE_ALETHE_PROOF = false;
```

and change it to true. 
You must now **rebuild Marabou** for the configuration change to take effect:

```bash
cd build
cmake --build ./
cd ..
```

Then rerun the same UNSAT verification query:

```bash
./build/Marabou model.onnx property.vnnlib \
    --prove-unsat
```

This time, Marabou should also produce an **Alethe proof file**.

You are encouraged to locate the generated proof file and examine its contents and structure.

---
# 5. Advanced

The previous sections conclude the introductory part of the tutorial. From this point onward, you are encouraged to further explore Marabou by trying the following:

* Extract satisfying assignments from SAT queries generated in this tutorial, visualize them as images, and verify that they indeed lead to misclassification.
* Check the Alethe proofs produced by Marabou for UNSAT queries using the [Carcara proof checker](https://ufmg-smite.github.io/carcara).
* Generate and verify your own verification queries using larger neural networks and your own properties.

# 6. Concluding Remarks

In this tutorial, you formulated formal verification queries for a deep neural network and used Marabou to solve them.
You are encouraged to continue experimenting with Marabou, and approach the development team for further questions and collaborations.
