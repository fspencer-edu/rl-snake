async function getJSON(url) {
  const res = await fetch(url);
  return await res.json();
}

function setText(id, value) {
  const el = document.getElementById(id);
  if (el) el.textContent = value;
}

function clearCanvas(ctx, w, h) {
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = '#020617';
  ctx.fillRect(0, 0, w, h);
}

function drawLineChart(canvasId, data, valueKey, label, stroke = '#60a5fa') {
  const canvas = document.getElementById(canvasId);
  const ctx = canvas.getContext('2d');
  const w = canvas.width;
  const h = canvas.height;
  clearCanvas(ctx, w, h);

  if (!data.length) return;

  const values = data.map(d => d[valueKey]);
  const min = Math.min(...values);
  const max = Math.max(...values);
  const range = Math.max(1e-6, max - min);

  ctx.strokeStyle = '#334155';
  ctx.lineWidth = 1;
  for (let i = 0; i < 5; i++) {
    const y = 20 + (i * (h - 40)) / 4;
    ctx.beginPath();
    ctx.moveTo(40, y);
    ctx.lineTo(w - 10, y);
    ctx.stroke();
  }
  ctx.fillStyle = '#cbd5e1';
  ctx.font = '14px Arial';
  ctx.fillText(label, 12, 16);
  ctx.fillText(String(max.toFixed(2)), 4, 26);
  ctx.fillText(String(min.toFixed(2)), 4, h - 10);

  ctx.strokeStyle = stroke;
  ctx.lineWidth = 2;
  ctx.beginPath();
  values.forEach((v, i) => {
    const x = 40 + (i * (w - 60)) / Math.max(1, values.length - 1);
    const y = h - 20 - ((v - min) / range) * (h - 40);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
}

function drawBoard(state) {
  const canvas = document.getElementById('board');
  const ctx = canvas.getContext('2d');
  const w = canvas.width;
  const h = canvas.height;
  clearCanvas(ctx, w, h);

  if (!state.game) return;

  const game = state.game;
  const cellW = w / game.width;
  const cellH = h / game.height;

  ctx.strokeStyle = '#1e293b';
  ctx.lineWidth = 1;
  for (let x = 0; x <= game.width; x++) {
    ctx.beginPath();
    ctx.moveTo(x * cellW, 0);
    ctx.lineTo(x * cellW, h);
    ctx.stroke();
  }
  for (let y = 0; y <= game.height; y++) {
    ctx.beginPath();
    ctx.moveTo(0, y * cellH);
    ctx.lineTo(w, y * cellH);
    ctx.stroke();
  }

  ctx.fillStyle = '#ef4444';
  ctx.fillRect(game.food[0] * cellW, game.food[1] * cellH, cellW, cellH);

  game.snake.forEach((segment, idx) => {
    ctx.fillStyle = idx === 0 ? '#22c55e' : '#10b981';
    ctx.fillRect(segment[0] * cellW + 1, segment[1] * cellH + 1, cellW - 2, cellH - 2);
  });
}

function drawNetwork(state) {
  const canvas = document.getElementById('network');
  const ctx = canvas.getContext('2d');
  const w = canvas.width;
  const h = canvas.height;
  clearCanvas(ctx, w, h);

  if (!state.network || !state.network.layers || !state.network.layers.length) return;

  const layersX = [80, 240, 400, 500];
  const nodeCounts = [14, 12, 12, 3];

  const positions = [];
  for (let li = 0; li < nodeCounts.length; li++) {
    const count = nodeCounts[li];
    const x = layersX[li];
    const arr = [];
    for (let i = 0; i < count; i++) {
      const y = 30 + (i * (h - 60)) / Math.max(1, count - 1);
      arr.push({ x, y });
    }
    positions.push(arr);
  }
   ctx.lineWidth = 1;
  for (let li = 0; li < positions.length - 1; li++) {
    const weightInfo = state.network.layers[Math.min(li, state.network.layers.length - 1)];
    const sample = weightInfo.sample;

    positions[li].forEach((a, ai) => {
      positions[li + 1].forEach((b, bi) => {
        let weight = 0;
        if (sample && sample[bi] && sample[bi][ai] !== undefined) {
          weight = sample[bi][ai];
        }
        const alpha = Math.min(1, Math.abs(weight));
        ctx.strokeStyle = weight >= 0
          ? `rgba(96, 165, 250, ${0.15 + alpha * 0.45})`
          : `rgba(248, 113, 113, ${0.15 + alpha * 0.45})`;
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();
      });
    });
  }

  positions.forEach((layer, li) => {
    layer.forEach((n, ni) => {
      ctx.beginPath();
      ctx.arc(n.x, n.y, 8, 0, Math.PI * 2);
      if (li === positions.length - 1) {
        ctx.fillStyle = '#f59e0b';
      } else if (li === 0) {
        ctx.fillStyle = '#38bdf8';
      } else {
        ctx.fillStyle = '#a78bfa';
      }
      ctx.fill();
    });
  });

  ctx.fillStyle = '#cbd5e1';
  ctx.font = '14px Arial';
  ctx.fillText(`epsilon: ${state.network.epsilon?.toFixed?.(4) ?? state.network.epsilon}`, 10, 18);
}

async function refresh() {
  const [metrics, state] = await Promise.all([
    getJSON('/api/metrics'),
    getJSON('/api/state')
  ]);

  const latest = metrics.length ? metrics[metrics.length - 1] : null;
  if (latest) {
    setText('episode', latest.episode);
    setText('reward', latest.reward);
    setText('avg_reward', latest.avg_reward_50);
    setText('score', latest.score);
    setText('loss', latest.loss);
    setText('epsilon', latest.epsilon);
  }

  drawLineChart('rewardChart', metrics, 'reward', 'Reward');
  drawLineChart('lossChart', metrics, 'loss', 'Loss', '#f472b6');
  drawLineChart('epsilonChart', metrics, 'epsilon', 'Epsilon', '#34d399');
  drawLineChart('scoreChart', metrics, 'score', 'Score', '#f59e0b');
  drawBoard(state);
  drawNetwork(state);
}

refresh();
setInterval(refresh, 1000);