# SSP Spatial Cognition

A from-scratch Python implementation of **Spatial Semantic Pointers (SSPs)**, a vector-symbolic representation of continuous 2D space based on fractional binding, together with a spiking-neuron version built on the principles of the **Neural Engineering Framework (NEF)**. The project replicates the core results of Komer et al. (2019): storing objects at locations in a single memory vector and querying what is where.

Everything is implemented directly in NumPy, without Nengo or other neural simulation libraries.

## What it does

**Mathematical SSPs** (`src/ssp/`)
- Encodes a 2D position as `S(x, y) = X^x ⊛ Y^y`, where `X` and `Y` are random unitary vectors, `⊛` is circular convolution (computed via FFT), and `^` is fractional binding (exponentiation in the Fourier domain).
- Builds a spatial memory of objects: `M = Σ OBJ_i ⊛ S(x_i, y_i)`.
- Answers queries by unbinding:
  - **What is at (x, y)?** `M ⊛ S(x, y)⁻¹`, then the nearest object in the vocabulary
  - **Where is object A?** `M ⊛ A⁻¹`, then a coarse-to-fine similarity search over space
  - **Which objects are in a region?** unbinding with an integrated region SSP
- Supports adding and removing objects, and similarity heatmaps for visualization.

**Neural implementation** (`src/neurons/`, `src/encoding/`, `src/network/`)
- Leaky integrate-and-fire (LIF) neurons and populations, with both spiking dynamics and the rate approximation.
- NEF ensembles: random encoders, tuning curves (gain and bias from max rates and intercepts), and regularized least-squares decoders for representation and function computation.
- Ensemble-to-ensemble connections with weights `W = E · D` and a simple network simulator with probes.
- Neural SSP encoder (`(x, y) → SSP`), decoder (`SSP → (x, y)`) and circular convolution.

**Experiments** (`src/experiments/`) reproduce the paper's tests and save figures to `results/figures/`.

## Repository layout

```
src/
  ssp/
    fractional_binding.py     SpatialSemanticPointer: unitary vectors, convolution, fractional power, encode/decode, heatmaps
    spatial_memory.py         SpatialMemory: add/remove objects, location, object and region queries
    neural_convolution.py     NeuralCircularConvolution, NeuralSSPEncoder, NeuralSSPDecoder
  neurons/
    lif.py                    LIFNeuron, LIFPopulation
    tuning.py                 Tuning curves, gain/bias, activities
    population.py             Ensemble (NEF representation, decoder solving)
  encoding/
    encoders.py               EncoderGenerator
    decoders.py               DecoderSolver (regularized least squares)
  network/
    connection.py             Connection between ensembles
    network.py                Network simulator with probes
  experiments/
    object_detection.py       Non-neural query tests (single, missing, duplicate object; location; construct/readout)
    memory_retention.py       Traces left in memory after objects are removed
    neural_ssp.py             Neural communication channel, function computation, multiplication
    neural_queries.py         Neural spatial memory and neural query tests
    validation.py             Table 2 comparison and capacity curves
    generate_neural_visualizations.py  Side-by-side mathematical vs neural figures
  utils/
    visualization.py          Plotting helpers
tests/                        pytest suite for every module
notebooks/
  math_implementation.ipynb   Walkthrough of the mathematical SSP memory
  neural_ssp.ipynb            Walkthrough of the NEF components
results/figures/              Generated figures
```

## Getting started

Requires Python 3 with NumPy, Matplotlib and pytest.

```bash
git clone https://github.com/mistry-r/ssp-spatial-cognition.git
cd ssp-spatial-cognition
pip install numpy matplotlib pytest
```

Quick example (run from the repository root):

```python
from src.ssp.fractional_binding import SpatialSemanticPointer
from src.ssp.spatial_memory import SpatialMemory

ssp = SpatialSemanticPointer(dimensions=512, seed=42)
memory = SpatialMemory(ssp, dimensions=512, seed=42)

memory.add_object("A", 1.0, 1.0)
memory.add_object("B", -2.0, 3.0)

print(memory.query_location(1.0, 1.0))   # ('A', similarity)
print(memory.query_object("B"))          # [(x, y)] near (-2.0, 3.0)
```

## Running the experiments

Run each experiment as a module from the repository root. Figures are written to `results/figures/`.

```bash
python -m src.experiments.object_detection                 # non-neural query accuracy and figures
python -m src.experiments.memory_retention                 # memory traces after removal
python -m src.experiments.neural_ssp                       # NEF communication, functions, multiplication
python -m src.experiments.neural_queries                   # neural query tests
python -m src.experiments.validation                       # Table 2 comparison and capacity curves
python -m src.experiments.generate_neural_visualizations   # mathematical vs neural comparison figures
```

`validation.py` prints measured accuracy next to the values reported in Table 2 of the paper for each desideratum: query single object, missing object, location and duplicate object, and construct and read out an SSP.

## Running the tests

```bash
python -m pytest
```

The `*_relaxed.py` test files check the neural components with looser tolerances than their strict counterparts, since the neural approximation is noisier than the exact mathematical operations.

## Notes on the neural implementation

- Ensembles are evaluated with the LIF rate approximation for encoding and decoding; `LIFPopulation` also supports spiking simulation over time.
- `NeuralCircularConvolution` uses a hybrid approach: it computes the exact convolution, passes the result through a neural ensemble to add representational noise, and blends 70% neural with 30% exact output. A fully neural FFT-based convolution is left as future work.

## Reference

Komer, B., Stewart, T. C., Voelker, A. R., & Eliasmith, C. (2019). A neural representation of continuous space using fractional binding. *Proceedings of the 41st Annual Meeting of the Cognitive Science Society.*
