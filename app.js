let video, canvas, ctx, model;
let shoppingList = [];
let isRunning = true;
let lastDetections = [];

async function init() {
  video = document.getElementById('video');
  canvas = document.getElementById('overlay');
  ctx = canvas.getContext('2d');

  document.getElementById('status').textContent = 'Loading TensorFlow.js model...';

  try {
    // Load MobileNet for feature extraction (image similarity)
    model = await tf.loadLayersModel('https://tfhub.dev/google/tfjs-model/imagenet/mobilenet_v2_100_224/feature_vector/5/default/1', {fromTFHub: true});
    console.log('Model loaded');
  } catch (e) {
    console.error(e);
    document.getElementById('status').textContent = 'Model load failed. Using demo mode.';
  }

  await loadShoppingList();
  startCamera();
}

async function loadShoppingList() {
  try {
    const res = await fetch('items.json');
    const data = await res.json();
    shoppingList = data.items;
    renderList();
  } catch (e) {
    console.error('Failed to load items', e);
  }
}

function renderList() {
  const ul = document.getElementById('shopping-list');
  ul.innerHTML = shoppingList.map(item => `
    <li onclick="markFound(${item.id})">
      <strong>${item.name}</strong><br>
      <small>${item.brand}</small>
    </li>
  `).join('');
  
  updateProgress();
}

function updateProgress() {
  document.getElementById('progress').textContent = `0/${shoppingList.length}`;
}

async function startCamera() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "environment", width: {ideal: 640}, height: {ideal: 480} }
    });
    video.srcObject = stream;
    
    video.onloadedmetadata = () => {
      canvas.width = video.videoWidth || 640;
      canvas.height = video.videoHeight || 480;
      document.getElementById('status').textContent = 'AI Ready • Point at shelves';
      setInterval(processFrame, 800); // Balanced for mobile performance
    };
  } catch (err) {
    alert('Camera access failed: ' + err.message);
  }
}

async function processFrame() {
  if (!isRunning || !model || !video.videoWidth) return;

  ctx.clearRect(0, 0, canvas.width, canvas.height);

  try {
    // Extract features from current frame
    const tensor = tf.browser.fromPixels(video)
      .resizeBilinear([224, 224])
      .expandDims(0)
      .toFloat()
      .div(255);

    const frameEmbedding = await model.predict(tensor).data();

    // For each shopping item, we would compare similarity.
    // In this MVP we simulate detections with placeholder boxes.
    // Real version: pre-compute embeddings for reference images.

    lastDetections = simulateDetections(shoppingList, frameEmbedding);
    
    drawDetections(lastDetections);
    document.getElementById('status').textContent = `${lastDetections.length} item(s) highlighted`;

  } catch (e) {
    console.error(e);
  }
}

// Placeholder simulation - replace with real cosine similarity in full version
function simulateDetections(list, frameEmb) {
  const detections = [];
  const colors = ['#00ff88', '#ffcc00', '#4488ff'];
  
  list.forEach((item, index) => {
    if (Math.random() > 0.6) { // Simulate occasional detection
      detections.push({
        id: item.id,
        name: item.name,
        box: {
          x: 80 + (index * 70) % 300,
          y: 120 + (index * 40) % 200,
          width: 180,
          height: 140
        },
        color: colors[index % colors.length]
      });
    }
  });
  return detections;
}

function drawDetections(detections) {
  detections.forEach(det => {
    const {x, y, width, height, color, name} = det;
    
    // Draw bounding box
    ctx.strokeStyle = color;
    ctx.lineWidth = 5;
    ctx.strokeRect(x, y, width, height);
    
    // Label
    ctx.fillStyle = color;
    ctx.font = 'bold 18px Arial';
    ctx.fillText(name.split(' ').slice(0,3).join(' '), x + 8, y - 8);
    
    // Confidence-like bar
    ctx.fillStyle = 'rgba(255,255,255,0.7)';
    ctx.fillRect(x, y + height + 6, width * 0.7, 6);
  });
}

function toggleCamera() {
  isRunning = !isRunning;
  document.getElementById('toggle-btn').textContent = isRunning ? 'Pause' : 'Resume';
  document.getElementById('status').textContent = isRunning ? 'Scanning...' : 'Paused';
}

function markFound(id) {
  alert(`✅ Marked as found: ${shoppingList.find(i => i.id === id)?.name}`);
  // In full version: remove from active list or mark checked
}

async function addNewItem() {
  const name = prompt("Item name (e.g. Ben & Jerry's Cherry Garcia):");
  if (!name) return;
  
  const brand = prompt("Brand / Flavor details:", "");
  
  shoppingList.push({
    id: Date.now(),
    name: name,
    brand: brand || "Safeway Favorite",
    imageUrl: "https://picsum.photos/id/237/300/300",
    embedding: null
  });
  
  renderList();
  alert("Item added! Take photos in real use to improve recognition.");
}

function captureReference() {
  alert("📸 In full version this would capture current frame and add as reference image for a new item.");
  // Future: canvas.toDataURL() + save embedding
}

function clearList() {
  if (confirm("Clear entire list?")) {
    shoppingList = [];
    renderList();
  }
}

// Initialize
window.onload = init;