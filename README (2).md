# 🧠 NeuroCanvas — Neural Network Playground

Train a neural network from scratch, live in your browser. Pick a dataset, design the architecture, hit train, and watch the decision boundary reshape itself in real time — every bit of the math (forward pass, backpropagation, gradient descent) is hand-implemented in plain JavaScript. No TensorFlow.js, no ML library, no backend.

**[Live Demo](#)** — replace this with your GitHub Pages link after deploying (steps below)

![NeuroCanvas preview](https://via.placeholder.com/900x500/0A0E17/00D9FF?text=NeuroCanvas+%E2%80%94+Neural+Network+Playground)

## Features

- 🔢 **Real backpropagation from scratch** — forward pass, backward pass, and gradient descent implemented with plain arrays and loops, no ML libraries
- 🎛️ **Configurable architecture** — add or remove hidden layers, resize each one (1–8 neurons), and switch activation functions (tanh, ReLU, sigmoid) live
- 📊 **Four datasets** — XOR, concentric circles, Gaussian blobs, and interleaved spirals, each with an adjustable noise level
- 🎨 **Live decision boundary** — a 44×44 grid of predictions is redrawn every frame, colored by what the network currently believes about that region of space
- 📈 **Loss curve** — watch training loss drop in real time on its own chart
- ⏯️ **Full training controls** — play/pause, single-step one epoch at a time, adjustable learning rate and training speed, and instant reset
- 💻 **100% static** — pure HTML/CSS/JS, deploys anywhere that serves static files, including GitHub Pages

## Tech Stack

- Vanilla JavaScript (no framework, no build step, no bundler)
- Canvas API for the decision-boundary heatmap and loss chart
- A from-scratch feedforward neural network (`neuralnet.js`) — matrix/vector math via plain nested arrays, manual backpropagation, binary cross-entropy loss
- Google Fonts: [Sora](https://fonts.google.com/specimen/Sora), [Inter](https://fonts.google.com/specimen/Inter), [JetBrains Mono](https://fonts.google.com/specimen/JetBrains+Mono)

## Getting Started

```bash
git clone https://github.com/YOUR-USERNAME/neurocanvas.git
cd neurocanvas
open index.html   # or just double-click the file
```

No install, no dependencies, no server required.

## Deploying to GitHub Pages (free hosting)

1. Push this repo to GitHub.
2. Go to **Settings → Pages** in your repo.
3. Under **Source**, select the `main` branch and `/ (root)` folder, then **Save**.
4. Your app goes live at `https://YOUR-USERNAME.github.io/neurocanvas/` within a minute or two.
5. Update the "Live Demo" link at the top of this README.

## How it works

`neuralnet.js` implements a small `NeuralNetwork` class: weights and biases are plain nested arrays, initialized with scaled random values. Each training step runs a full-batch gradient descent pass — forward propagation through every layer, then backpropagation using the standard chain rule, averaging gradients across the dataset before applying a single weight update. For the output layer, the code uses the well-known simplification that combining a sigmoid activation with binary cross-entropy loss reduces the output-layer error term to simply `prediction - true_label`.

`app.js` owns all the UI wiring and rendering: it keeps a small `state` object (dataset, architecture, hyperparameters, loss history), rebuilds the network whenever the architecture or dataset changes, and runs the training loop via `requestAnimationFrame` — a configurable number of epochs run per animation frame, after which both canvases redraw.

## Project Structure

```
neurocanvas/
├── index.html      # layout: controls sidebar + visualization panel
├── styles.css       # dark "deep space" theme
├── neuralnet.js     # the neural network itself — forward/backprop/datasets
├── app.js           # UI wiring, training loop, canvas rendering
└── README.md
```

## Possible Extensions

- Mini-batch / stochastic gradient descent with a batch-size control
- Momentum or Adam optimizer as alternatives to plain gradient descent
- Export/import trained weights as JSON
- A live diagram of the network itself with animated activations per neuron
- Multi-class (not just binary) classification datasets

## License

MIT — free to use, modify, and share.

---

Built as a portfolio project demonstrating both machine learning fundamentals and front-end engineering — the entire training pipeline runs in the browser with zero dependencies.
