// Jika frontend dibuka terpisah dari backend, ubah API_BASE menjadi "http://127.0.0.1:8000"
const API_BASE = "";

const SAMPLES = {
  ham: "Halo mas, jadi rapat evaluasi proyek besok jam 10 pagi di ruang meeting lantai 2? Tolong bawa laporannya ya.",
  spam: "PROMO SPESIAL! Diskon hingga 70% paket kuota 50GB khusus hari ini! Aktifkan sekarang di *123*55# atau cek voucher gratis Anda. S&K berlaku.",
  phishing: "PERINGATAN KEAMANAN: Rekening m-banking Anda terindikasi aktivitas mencurigakan dan akan diblokir. Segera verifikasi PIN dan OTP Anda di http://192.168.45.12/verifikasi atau unduh aplikasi_keamanan.apk"
};

const statusBadge = document.getElementById("model-status-badge");
const messageInput = document.getElementById("message-input");
const analyzeBtn = document.getElementById("analyze-btn");
const clearBtn = document.getElementById("clear-btn");
const resultCard = document.getElementById("result-card");
const resultBadge = document.getElementById("result-badge");
const resultConfidence = document.getElementById("result-confidence");
const resultDescription = document.getElementById("result-description");
const probBars = document.getElementById("prob-bars");
const indicatorsList = document.getElementById("indicators-list");
const historyList = document.getElementById("history-list");
const clearHistoryBtn = document.getElementById("clear-history-btn");

const batchInput = document.getElementById("batch-input");
const batchBtn = document.getElementById("batch-btn");
const batchResultCard = document.getElementById("batch-result-card");
const batchTableBody = document.getElementById("batch-table-body");
const metricsContent = document.getElementById("metrics-content");

const HISTORY_KEY = "ml_msg_detector_history";

function getBadgeClass(label) {
  const lower = label.toLowerCase();
  if (lower === "ham") return "badge-ham";
  if (lower === "spam") return "badge-spam";
  return "badge-phishing";
}

function getFillClass(label) {
  const lower = label.toLowerCase();
  if (lower === "ham") return "fill-ham";
  if (lower === "spam") return "fill-spam";
  return "fill-phishing";
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML;
}

document.querySelectorAll(".tab").forEach((tabBtn) => {
  tabBtn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    tabBtn.classList.add("active");
    document.getElementById(`tab-${tabBtn.dataset.tab}`).classList.add("active");
  });
});

document.querySelectorAll(".btn-chip").forEach((btn) => {
  btn.addEventListener("click", () => {
    messageInput.value = SAMPLES[btn.dataset.sample] || "";
  });
});

clearBtn.addEventListener("click", () => {
  messageInput.value = "";
  resultCard.classList.add("hidden");
});

function saveHistory(text, label, confidence) {
  const history = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
  history.unshift({
    text: text.slice(0, 140),
    label,
    confidence,
    time: new Date().toLocaleTimeString("id-ID"),
  });
  localStorage.setItem(HISTORY_KEY, JSON.stringify(history.slice(0, 10)));
  renderHistory();
}

function renderHistory() {
  const history = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
  if (!history.length) {
    historyList.innerHTML = `<p class="muted">Belum ada riwayat analisis.</p>`;
    return;
  }
  historyList.innerHTML = history
    .map(
      (item) => `
      <div class="history-item">
        <span class="history-snippet" title="${escapeHtml(item.text)}">${escapeHtml(item.text)}</span>
        <span>
          <span class="class-badge ${getBadgeClass(item.label)}">${escapeHtml(item.label)}</span>
          <small class="muted">${(item.confidence * 100).toFixed(1)}%</small>
        </span>
      </div>`
    )
    .join("");
}

clearHistoryBtn.addEventListener("click", () => {
  localStorage.removeItem(HISTORY_KEY);
  renderHistory();
});

async function fetchModelInfo() {
  try {
    const res = await fetch(`${API_BASE}/api/model-info`);
    const data = await res.json();

    if (data.model_loaded) {
      statusBadge.textContent = "Model Aktif";
      statusBadge.className = "status-badge status-ok";
    } else {
      statusBadge.textContent = "Model Belum Dilatih";
      statusBadge.className = "status-badge status-warn";
    }

    renderMetrics(data);
  } catch (err) {
    statusBadge.textContent = "Backend Tidak Terhubung";
    statusBadge.className = "status-badge status-warn";
    metricsContent.innerHTML = `<p class="muted">Gagal terhubung ke server Python. Pastikan Uvicorn berjalan.</p>`;
  }
}

function renderMetrics(data) {
  if (!data.model_loaded) {
    metricsContent.innerHTML = `
      <p class="muted">Model belum ditemukan di <code>${escapeHtml(data.model_path)}</code>.</p>
      <p class="muted" style="margin-top:8px;">Jalankan perintah pelatihan terlebih dahulu: <code>python -m ml.train --data-dir data/</code></p>
    `;
    return;
  }

  const m = data.metrics || {};
  if (!m.accuracy) {
    metricsContent.innerHTML = `<p class="muted">Model aktif, namun file metrik evaluasi tidak ditemukan.</p>`;
    return;
  }

  metricsContent.innerHTML = `
    <p class="muted">Dataset: <strong>${escapeHtml(m.dataset || "-")}</strong></p>
    <div class="metrics-grid">
      <div class="metric-box">
        <div class="label-caption">Accuracy</div>
        <div class="value">${(m.accuracy * 100).toFixed(2)}%</div>
      </div>
      <div class="metric-box">
        <div class="label-caption">Macro F1</div>
        <div class="value">${(m.macro_f1 * 100).toFixed(2)}%</div>
      </div>
      <div class="metric-box">
        <div class="label-caption">Total Sampel</div>
        <div class="value">${(m.total_samples || 0).toLocaleString("id-ID")}</div>
      </div>
      <div class="metric-box">
        <div class="label-caption">Data Uji</div>
        <div class="value">${(m.test_samples || 0).toLocaleString("id-ID")}</div>
      </div>
    </div>
    <p class="muted">Terakhir dilatih: ${escapeHtml(data.trained_at || "-")}</p>
  `;
}

analyzeBtn.addEventListener("click", async () => {
  const text = messageInput.value.trim();
  if (!text) {
    alert("Masukkan teks pesan terlebih dahulu.");
    return;
  }

  analyzeBtn.disabled = true;
  analyzeBtn.textContent = "Menganalisis...";

  try {
    const res = await fetch(`${API_BASE}/api/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Terjadi kesalahan pada server.");
    }

    renderSingleResult(data);
    saveHistory(text, data.label, data.confidence);
  } catch (err) {
    alert(err.message);
  } finally {
    analyzeBtn.disabled = false;
    analyzeBtn.textContent = "Analisis Pesan";
  }
});

function renderSingleResult(data) {
  resultCard.classList.remove("hidden");
  resultBadge.textContent = data.label;
  resultBadge.className = `class-badge ${getBadgeClass(data.label)}`;
  resultConfidence.textContent = `Keyakinan: ${(data.confidence * 100).toFixed(2)}%`;
  resultDescription.textContent = data.description || "";

  const probs = data.probabilities || {};
  probBars.innerHTML = Object.entries(probs)
    .sort((a, b) => b[1] - a[1])
    .map(
      ([label, prob]) => `
      <div class="prob-row">
        <span>${escapeHtml(label)}</span>
        <div class="prob-track">
          <div class="prob-fill ${getFillClass(label)}" style="width: ${(prob * 100).toFixed(1)}%"></div>
        </div>
        <span>${(prob * 100).toFixed(1)}%</span>
      </div>`
    )
    .join("");

  const indicators = data.risk_analysis?.indicators || [];
  if (indicators.length) {
    indicatorsList.innerHTML = indicators.map((i) => `<li>${escapeHtml(i)}</li>`).join("");
  } else {
    indicatorsList.innerHTML = `<li class="muted">Tidak ada indikator mencurigakan berbasis aturan yang terdeteksi.</li>`;
  }
}

batchBtn.addEventListener("click", async () => {
  const lines = batchInput.value
    .split("\n")
    .map((l) => l.trim())
    .filter(Boolean);

  if (!lines.length) {
    alert("Masukkan minimal 1 baris pesan.");
    return;
  }

  batchBtn.disabled = true;
  batchBtn.textContent = "Memproses...";

  try {
    const res = await fetch(`${API_BASE}/api/predict-batch`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ texts: lines }),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Gagal memproses batch.");
    }

    batchResultCard.classList.remove("hidden");
    batchTableBody.innerHTML = data.results
      .map(
        (item, idx) => `
        <tr>
          <td>${idx + 1}</td>
          <td>${escapeHtml(lines[idx].slice(0, 90))}${lines[idx].length > 90 ? "..." : ""}</td>
          <td><span class="class-badge ${getBadgeClass(item.label)}">${escapeHtml(item.label)}</span></td>
          <td>${(item.confidence * 100).toFixed(2)}%</td>
        </tr>`
      )
      .join("");
  } catch (err) {
    alert(err.message);
  } finally {
    batchBtn.disabled = false;
    batchBtn.textContent = "Analisis Semua Baris";
  }
});

renderHistory();
fetchModelInfo();
