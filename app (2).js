/* ===========================================================
   NeuroCanvas — app logic
   Wires up controls, runs the training loop, renders both canvases.
   =========================================================== */

(function () {
  'use strict';

  const COLOR_A = { r: 255, g: 61, b: 113 };   // class 0 — magenta/red
  const COLOR_B = { r: 0, g: 229, b: 160 };    // class 1 — teal/green
  const ACCENT = '#00D9FF';

  // -----------------------------------------------------------
  // State
  // -----------------------------------------------------------
  const state = {
    datasetType: 'xor',
    noise: 0.1,
    hiddenLayers: [6, 6],
    activation: 'tanh',
    learningRate: 0.3,
    speed: 3,
    isTraining: false,
    epoch: 0,
    lossHistory: [],
    data: []
  };

  let network = null;

  function buildNetwork() {
    const layerSizes = [2, ...state.hiddenLayers, 1];
    network = new NeuralNetwork(layerSizes, state.activation);
  }

  function regenerateData() {
    state.data = generateDataset(state.datasetType, 100, state.noise);
  }

  function resetTraining() {
    buildNetwork();
    state.epoch = 0;
    state.lossHistory = [];
    updateStats(null, null);
    renderAll();
  }

  // -----------------------------------------------------------
  // Dataset chips
  // -----------------------------------------------------------
  document.querySelectorAll('#datasetChips .chip').forEach(chip => {
    chip.addEventListener('click', () => {
      document.querySelectorAll('#datasetChips .chip').forEach(c => c.classList.remove('active'));
      chip.classList.add('active');
      state.datasetType = chip.dataset.dataset;
      regenerateData();
      resetTraining();
    });
  });

  document.getElementById('regenerateBtn').addEventListener('click', () => {
    regenerateData();
    resetTraining();
  });

  const noiseSlider = document.getElementById('noiseSlider');
  const noiseValue = document.getElementById('noiseValue');
  noiseSlider.addEventListener('input', () => {
    state.noise = parseFloat(noiseSlider.value);
    noiseValue.textContent = state.noise.toFixed(2);
    regenerateData();
    resetTraining();
  });

  // -----------------------------------------------------------
  // Activation chips
  // -----------------------------------------------------------
  document.querySelectorAll('#activationChips .chip').forEach(chip => {
    chip.addEventListener('click', () => {
      document.querySelectorAll('#activationChips .chip').forEach(c => c.classList.remove('active'));
      chip.classList.add('active');
      state.activation = chip.dataset.activation;
      resetTraining();
    });
  });

  // -----------------------------------------------------------
  // Layer editor
  // -----------------------------------------------------------
  const layerEditor = document.getElementById('layerEditor');

  function renderLayerEditor() {
    layerEditor.innerHTML = '';
    state.hiddenLayers.forEach((size, idx) => {
      const row = document.createElement('div');
      row.className = 'layer-row';
      row.innerHTML = `
        <span class="layer-row-label">Layer ${idx + 1}</span>
        <input type="range" min="1" max="8" step="1" value="${size}" data-layer-idx="${idx}">
        <span class="layer-row-value">${size}</span>
      `;
      const input = row.querySelector('input');
      const valueLabel = row.querySelector('.layer-row-value');
      input.addEventListener('input', () => {
        const v = parseInt(input.value, 10);
        state.hiddenLayers[idx] = v;
        valueLabel.textContent = v;
      });
      input.addEventListener('change', () => resetTraining());
      layerEditor.appendChild(row);
    });
  }

  document.getElementById('addLayerBtn').addEventListener('click', () => {
    if (state.hiddenLayers.length >= 4) return;
    state.hiddenLayers.push(4);
    renderLayerEditor();
    resetTraining();
  });

  document.getElementById('removeLayerBtn').addEventListener('click', () => {
    if (state.hiddenLayers.length <= 1) return;
    state.hiddenLayers.pop();
    renderLayerEditor();
    resetTraining();
  });

  // -----------------------------------------------------------
  // Training controls
  // -----------------------------------------------------------
  const lrSlider = document.getElementById('lrSlider');
  const lrValue = document.getElementById('lrValue');
  lrSlider.addEventListener('input', () => {
    state.learningRate = parseFloat(lrSlider.value);
    lrValue.textContent = state.learningRate.toFixed(2);
  });

  const speedSlider = document.getElementById('speedSlider');
  const speedValue = document.getElementById('speedValue');
  speedSlider.addEventListener('input', () => {
    state.speed = parseInt(speedSlider.value, 10);
    speedValue.textContent = state.speed;
  });

  const playPauseBtn = document.getElementById('playPauseBtn');
  playPauseBtn.addEventListener('click', () => {
    state.isTraining = !state.isTraining;
    playPauseBtn.textContent = state.isTraining ? '⏸ Pause' : '▶ Train';
    playPauseBtn.classList.toggle('is-training', state.isTraining);
    if (state.isTraining) requestAnimationFrame(trainingLoop);
  });

  document.getElementById('stepBtn').addEventListener('click', () => {
    runEpochs(1);
    renderAll();
  });

  document.getElementById('resetNetBtn').addEventListener('click', () => {
    state.isTraining = false;
    playPauseBtn.textContent = '▶ Train';
    playPauseBtn.classList.remove('is-training');
    resetTraining();
  });

  // -----------------------------------------------------------
  // Training loop
  // -----------------------------------------------------------
  function runEpochs(count) {
    let lastLoss = null;
    for (let i = 0; i < count; i++) {
      lastLoss = network.trainStep(state.data, state.learningRate);
      state.epoch++;
      state.lossHistory.push(lastLoss);
    }
    const acc = network.accuracy(state.data);
    updateStats(lastLoss, acc);
  }

  function trainingLoop() {
    if (!state.isTraining) return;
    runEpochs(state.speed);
    renderAll();
    requestAnimationFrame(trainingLoop);
  }

  function updateStats(loss, acc) {
    document.getElementById('epochStat').textContent = state.epoch;
    document.getElementById('lossStat').textContent = loss === null ? '—' : loss.toFixed(4);
    document.getElementById('accStat').textContent = acc === null ? '—' : (acc * 100).toFixed(1) + '%';
  }

  // -----------------------------------------------------------
  // Canvas rendering
  // -----------------------------------------------------------
  const boundaryCanvas = document.getElementById('boundaryCanvas');
  const boundaryCtx = boundaryCanvas.getContext('2d');
  const lossCanvas = document.getElementById('lossCanvas');
  const lossCtx = lossCanvas.getContext('2d');

  function lerpColor(a, b, t) {
    return {
      r: a.r + (b.r - a.r) * t,
      g: a.g + (b.g - a.g) * t,
      b: a.b + (b.b - a.b) * t
    };
  }

  function drawDecisionBoundary() {
    const size = boundaryCanvas.width;
    const resolution = 44;
    const cellSize = size / resolution;

    for (let gx = 0; gx < resolution; gx++) {
      for (let gy = 0; gy < resolution; gy++) {
        const x1 = ((gx + 0.5) / resolution) * 2 - 1;
        const x2 = 1 - ((gy + 0.5) / resolution) * 2;
        const p = network.predict([x1, x2]);
        const c = lerpColor(COLOR_A, COLOR_B, p);
        // darken toward panel background so it doesn't overpower the data dots
        boundaryCtx.fillStyle = `rgba(${c.r | 0}, ${c.g | 0}, ${c.b | 0}, 0.55)`;
        boundaryCtx.fillRect(gx * cellSize, gy * cellSize, cellSize + 1, cellSize + 1);
      }
    }

    // overlay data points
    state.data.forEach(sample => {
      const [x1, x2] = sample.x;
      const px = ((x1 + 1) / 2) * size;
      const py = ((1 - x2) / 2) * size;
      const color = sample.y === 1 ? COLOR_B : COLOR_A;
      boundaryCtx.beginPath();
      boundaryCtx.arc(px, py, 4, 0, Math.PI * 2);
      boundaryCtx.fillStyle = `rgb(${color.r}, ${color.g}, ${color.b})`;
      boundaryCtx.fill();
      boundaryCtx.lineWidth = 1.5;
      boundaryCtx.strokeStyle = 'rgba(10, 14, 23, 0.8)';
      boundaryCtx.stroke();
    });
  }

  function drawLossChart() {
    const w = lossCanvas.width;
    const h = lossCanvas.height;
    lossCtx.clearRect(0, 0, w, h);

    const padding = 30;
    const history = state.lossHistory;

    // axes
    lossCtx.strokeStyle = 'rgba(124, 138, 173, 0.3)';
    lossCtx.lineWidth = 1;
    lossCtx.beginPath();
    lossCtx.moveTo(padding, padding);
    lossCtx.lineTo(padding, h - padding);
    lossCtx.lineTo(w - padding, h - padding);
    lossCtx.stroke();

    if (history.length < 2) {
      lossCtx.fillStyle = 'rgba(124, 138, 173, 0.6)';
      lossCtx.font = '13px Inter, sans-serif';
      lossCtx.textAlign = 'center';
      lossCtx.fillText('Press Train to begin', w / 2, h / 2);
      return;
    }

    const maxLoss = Math.max(...history, 0.1) * 1.05;
    const plotW = w - padding * 2;
    const plotH = h - padding * 2;

    lossCtx.strokeStyle = ACCENT;
    lossCtx.lineWidth = 2;
    lossCtx.beginPath();
    history.forEach((loss, i) => {
      const x = padding + (i / (history.length - 1)) * plotW;
      const y = padding + (1 - loss / maxLoss) * plotH;
      if (i === 0) lossCtx.moveTo(x, y);
      else lossCtx.lineTo(x, y);
    });
    lossCtx.stroke();

    // y-axis labels
    lossCtx.fillStyle = 'rgba(124, 138, 173, 0.8)';
    lossCtx.font = '11px JetBrains Mono, monospace';
    lossCtx.textAlign = 'right';
    lossCtx.fillText(maxLoss.toFixed(2), padding - 6, padding + 4);
    lossCtx.fillText('0.00', padding - 6, h - padding + 4);
  }

  function renderAll() {
    drawDecisionBoundary();
    drawLossChart();
  }

  // -----------------------------------------------------------
  // Init
  // -----------------------------------------------------------
  renderLayerEditor();
  regenerateData();
  buildNetwork();
  renderAll();

})();
