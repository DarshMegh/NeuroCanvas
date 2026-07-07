/* ===========================================================
   NeuroCanvas — neural network core
   A small feedforward network with manual backpropagation,
   implemented from scratch in plain JS (no ML libraries).
   =========================================================== */

// -----------------------------------------------------------
// Activation functions (and their derivatives, expressed
// in terms of the activated output `a`, not the raw input `z`)
// -----------------------------------------------------------
const ACTIVATIONS = {
  tanh: {
    fn: (z) => Math.tanh(z),
    deriv: (a) => 1 - a * a
  },
  relu: {
    fn: (z) => Math.max(0, z),
    deriv: (a) => (a > 0 ? 1 : 0)
  },
  sigmoid: {
    fn: (z) => 1 / (1 + Math.exp(-z)),
    deriv: (a) => a * (1 - a)
  }
};

function sigmoid(z) {
  return 1 / (1 + Math.exp(-z));
}

// -----------------------------------------------------------
// Small matrix/vector helpers (plain nested arrays)
// -----------------------------------------------------------
function randomWeight(fanIn) {
  // scaled random init to keep early activations well-behaved
  return (Math.random() * 2 - 1) * Math.sqrt(2 / fanIn);
}

function zerosVec(n) {
  return new Array(n).fill(0);
}

// -----------------------------------------------------------
// NeuralNetwork
// layerSizes: e.g. [2, 6, 6, 1] — input, hidden(s), output
// -----------------------------------------------------------
class NeuralNetwork {
  constructor(layerSizes, activationName) {
    this.layerSizes = layerSizes;
    this.activationName = activationName;
    this.activation = ACTIVATIONS[activationName] || ACTIVATIONS.tanh;
    this.reset();
  }

  reset() {
    const sizes = this.layerSizes;
    this.weights = []; // weights[l]: matrix [sizes[l+1]][sizes[l]]
    this.biases = [];  // biases[l]: vector [sizes[l+1]]

    for (let l = 0; l < sizes.length - 1; l++) {
      const fanIn = sizes[l];
      const fanOut = sizes[l + 1];
      const W = [];
      for (let j = 0; j < fanOut; j++) {
        const row = [];
        for (let i = 0; i < fanIn; i++) row.push(randomWeight(fanIn));
        W.push(row);
      }
      this.weights.push(W);
      this.biases.push(zerosVec(fanOut));
    }
  }

  setActivation(name) {
    this.activationName = name;
    this.activation = ACTIVATIONS[name] || ACTIVATIONS.tanh;
  }

  /** Forward pass for a single example. Returns { activations, } for use in backprop. */
  forwardCache(x) {
    const activations = [x];
    const numLayers = this.weights.length;

    for (let l = 0; l < numLayers; l++) {
      const W = this.weights[l];
      const b = this.biases[l];
      const prev = activations[l];
      const isOutputLayer = l === numLayers - 1;
      const out = new Array(W.length);

      for (let j = 0; j < W.length; j++) {
        let z = b[j];
        const row = W[j];
        for (let i = 0; i < prev.length; i++) z += row[i] * prev[i];
        out[j] = isOutputLayer ? sigmoid(z) : this.activation.fn(z);
      }
      activations.push(out);
    }
    return activations;
  }

  predict(x) {
    const activations = this.forwardCache(x);
    return activations[activations.length - 1][0];
  }

  /**
   * One full-batch gradient descent step over the given dataset.
   * dataset: array of { x: [..], y: 0|1 }
   * Returns the mean binary cross-entropy loss for this step (pre-update).
   */
  trainStep(dataset, learningRate) {
    const numLayers = this.weights.length;
    const gradW = this.weights.map(W => W.map(row => zerosVec(row.length)));
    const gradB = this.biases.map(b => zerosVec(b.length));

    let totalLoss = 0;
    const n = dataset.length;

    for (const sample of dataset) {
      const activations = this.forwardCache(sample.x);
      const output = activations[numLayers][0];
      const y = sample.y;

      // clip to avoid log(0)
      const clipped = Math.min(Math.max(output, 1e-7), 1 - 1e-7);
      totalLoss += -(y * Math.log(clipped) + (1 - y) * Math.log(1 - clipped));

      // Backprop. delta for output layer (sigmoid + BCE simplifies to a - y)
      let delta = [output - y];

      for (let l = numLayers - 1; l >= 0; l--) {
        const prevActivations = activations[l];
        const W = this.weights[l];

        for (let j = 0; j < W.length; j++) {
          gradB[l][j] += delta[j];
          for (let i = 0; i < prevActivations.length; i++) {
            gradW[l][j][i] += delta[j] * prevActivations[i];
          }
        }

        if (l > 0) {
          const prevSize = prevActivations.length;
          const newDelta = zerosVec(prevSize);
          for (let i = 0; i < prevSize; i++) {
            let sum = 0;
            for (let j = 0; j < W.length; j++) sum += W[j][i] * delta[j];
            const a = prevActivations[i];
            newDelta[i] = sum * this.activation.deriv(a);
          }
          delta = newDelta;
        }
      }
    }

    // Apply averaged gradients
    for (let l = 0; l < numLayers; l++) {
      const W = this.weights[l];
      const b = this.biases[l];
      for (let j = 0; j < W.length; j++) {
        b[j] -= learningRate * (gradB[l][j] / n);
        for (let i = 0; i < W[j].length; i++) {
          W[j][i] -= learningRate * (gradW[l][j][i] / n);
        }
      }
    }

    return totalLoss / n;
  }

  accuracy(dataset) {
    let correct = 0;
    for (const sample of dataset) {
      const pred = this.predict(sample.x) >= 0.5 ? 1 : 0;
      if (pred === sample.y) correct++;
    }
    return correct / dataset.length;
  }
}

// -----------------------------------------------------------
// Dataset generators — all points live roughly in [-1, 1]^2
// -----------------------------------------------------------
function gaussianNoise(scale) {
  // Box-Muller transform
  const u = Math.random() || 1e-9;
  const v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v) * scale;
}

function generateDataset(type, perClass, noiseLevel) {
  const noise = 0.05 + noiseLevel * 0.35;
  const data = [];

  if (type === 'xor') {
    for (let i = 0; i < perClass * 2; i++) {
      const x1 = Math.random() * 2 - 1;
      const x2 = Math.random() * 2 - 1;
      const y = (x1 * x2 >= 0) ? 1 : 0;
      data.push({
        x: [clamp11(x1 + gaussianNoise(noise * 0.4)), clamp11(x2 + gaussianNoise(noise * 0.4))],
        y
      });
    }
  } else if (type === 'circle') {
    for (let i = 0; i < perClass * 2; i++) {
      const angle = Math.random() * 2 * Math.PI;
      const isInner = i < perClass;
      const baseR = isInner ? Math.random() * 0.45 : 0.65 + Math.random() * 0.35;
      const r = baseR + gaussianNoise(noise * 0.3);
      const x1 = r * Math.cos(angle);
      const x2 = r * Math.sin(angle);
      data.push({ x: [clamp11(x1), clamp11(x2)], y: isInner ? 1 : 0 });
    }
  } else if (type === 'blobs') {
    const centers = [[-0.5, -0.5], [0.5, 0.5]];
    for (let cls = 0; cls < 2; cls++) {
      const [cx, cy] = centers[cls];
      for (let i = 0; i < perClass; i++) {
        const x1 = cx + gaussianNoise(0.25 + noise * 0.5);
        const x2 = cy + gaussianNoise(0.25 + noise * 0.5);
        data.push({ x: [clamp11(x1), clamp11(x2)], y: cls });
      }
    }
  } else if (type === 'spiral') {
    for (let cls = 0; cls < 2; cls++) {
      const deltaAngle = cls === 0 ? 0 : Math.PI;
      for (let i = 0; i < perClass; i++) {
        const t = i / perClass;
        const r = t * 0.9;
        const angle = t * 3.5 * Math.PI + deltaAngle;
        const x1 = r * Math.cos(angle) + gaussianNoise(noise * 0.5);
        const x2 = r * Math.sin(angle) + gaussianNoise(noise * 0.5);
        data.push({ x: [clamp11(x1), clamp11(x2)], y: cls });
      }
    }
  }

  return shuffle(data);
}

function clamp11(v) {
  return Math.max(-1, Math.min(1, v));
}

function shuffle(arr) {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { NeuralNetwork, generateDataset };
}
