/* main.js — PropSense frontend logic */

const API = "";   // empty = same origin; change to "http://localhost:5000" for dev

// ── Helpers ──────────────────────────────────────────────────────────────────
const fmt = (n) =>
  n >= 1e7
    ? "₹" + (n / 1e7).toFixed(2) + " Cr"
    : n >= 1e5
    ? "₹" + (n / 1e5).toFixed(1) + " L"
    : "₹" + n.toLocaleString("en-IN");

const fmtShort = (n) =>
  n >= 1e7
    ? "₹" + (n / 1e7).toFixed(2) + " Cr"
    : "₹" + (n / 1e5).toFixed(1) + " L";

// ── Counter controls ──────────────────────────────────────────────────────────
function changeCounter(id, delta) {
  const el  = document.getElementById(id);
  const min = parseInt(el.dataset.min || 1);
  const max = parseInt(el.dataset.max || 6);
  let   val = parseInt(el.dataset.val) + delta;
  val = Math.min(Math.max(val, min), max);
  el.dataset.val = val;
  el.querySelector(".counter-val").textContent = val;
}

// ── Load locations & model info on page load ──────────────────────────────────
async function loadLocations() {
  try {
    const res  = await fetch(`${API}/api/locations`);
    const data = await res.json();
    const sel  = document.getElementById("location");
    data.locations.forEach((loc) => {
      const opt   = document.createElement("option");
      opt.value   = loc;
      opt.textContent = loc;
      sel.appendChild(opt);
    });
  } catch (e) {
    console.warn("Could not load locations:", e);
  }
}

async function loadModelInfo() {
  try {
    const res  = await fetch(`${API}/api/model-info`);
    const data = await res.json();

    // Update R² badge
    const rf = data.model_comparison?.["Random Forest"];
    if (rf) {
      document.getElementById("badge-r2").textContent = `R² ${rf.R2}`;
    }

    // Algorithm comparison
    const comp     = data.model_comparison || {};
    const maxRmse  = Math.max(...Object.values(comp).map((m) => m.RMSE));
    const rows     = document.getElementById("model-comparison");
    rows.innerHTML = "";
    const isBest   = (name) => name === "Random Forest";
    Object.entries(comp).forEach(([name, metrics]) => {
      const pct = Math.round((1 - metrics.RMSE / maxRmse) * 100);
      rows.innerHTML += `
        <div class="comp-row">
          <span class="comp-name">${name}</span>
          <div class="comp-bar-wrap">
            <div class="comp-bar ${isBest(name) ? "best" : ""}"
                 style="width:${Math.max(pct,8)}%"></div>
          </div>
          <span class="comp-r2">${metrics.R2}</span>
        </div>`;
    });

    // Feature importance bars
    const fi     = data.top_features || {};
    const maxFi  = Math.max(...Object.values(fi));
    const fbars  = document.getElementById("feature-bars");
    fbars.innerHTML = "";
    Object.entries(fi).forEach(([name, val]) => {
      const short = name.replace("loc_", "").replace("_", " ");
      const pct   = Math.round((val / maxFi) * 100);
      fbars.innerHTML += `
        <div class="feat-row">
          <span class="feat-name">${short}</span>
          <div class="feat-bar-wrap">
            <div class="feat-bar" style="width:${pct}%"></div>
          </div>
          <span class="feat-pct">${(val * 100).toFixed(1)}%</span>
        </div>`;
    });
  } catch (e) {
    console.warn("Could not load model info:", e);
  }
}

// ── Predict ───────────────────────────────────────────────────────────────────
async function predict() {
  const errEl   = document.getElementById("error-msg");
  const btnText = document.getElementById("btn-text");
  const spinner = document.getElementById("btn-spinner");
  errEl.style.display = "none";

  // Collect inputs
  const location  = document.getElementById("location").value;
  const sqft      = parseFloat(document.getElementById("sqft").value);
  const floor     = parseInt(document.getElementById("floor").value) || 0;
  const bedrooms  = parseInt(document.getElementById("bedrooms-counter").dataset.val);
  const bathrooms = parseInt(document.getElementById("bathrooms-counter").dataset.val);
  const balconies = parseInt(document.getElementById("balconies-counter").dataset.val);
  const age_years = parseInt(document.getElementById("age").value);

  // Validate
  if (!location) { showError("Please choose a location."); return; }
  if (!sqft || sqft < 200) { showError("Please enter a valid sqft (≥ 200)."); return; }

  // Loading state
  btnText.textContent = "Calculating…";
  spinner.style.display = "inline-block";
  document.getElementById("predict-btn").disabled = true;

  try {
    const res  = await fetch(`${API}/api/predict`, {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify({ location, sqft, bedrooms, bathrooms,
                                balconies, age_years, floor }),
    });
    const data = await res.json();

    if (data.error) { showError(data.error); return; }

    showResult(data);
  } catch (e) {
    showError("Could not reach the server. Make sure the Flask API is running.");
  } finally {
    btnText.textContent = "Estimate Price";
    spinner.style.display = "none";
    document.getElementById("predict-btn").disabled = false;
  }
}

function showResult(data) {
  document.getElementById("result-location").textContent =
    `📍 ${data.location}`;

  document.getElementById("result-price").textContent =
    fmt(data.predicted_price);

  document.getElementById("result-range").textContent =
    `Likely between ${fmtShort(data.price_low)} – ${fmtShort(data.price_high)}`;

  document.getElementById("res-sqft").textContent =
    data.inputs.sqft.toLocaleString("en-IN");

  document.getElementById("res-ppsf").textContent =
    Math.round(data.price_per_sqft).toLocaleString("en-IN");

  document.getElementById("res-bed").textContent  = data.inputs.bedrooms;
  document.getElementById("res-bath").textContent = data.inputs.bathrooms;

  document.getElementById("conf-low").textContent  = fmtShort(data.price_low);
  document.getElementById("conf-high").textContent = fmtShort(data.price_high);

  const panel = document.getElementById("result-panel");
  panel.style.display = "block";
  panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function showError(msg) {
  const el = document.getElementById("error-msg");
  el.textContent   = "⚠ " + msg;
  el.style.display = "block";
}

function resetForm() {
  document.getElementById("result-panel").style.display = "none";
  document.getElementById("error-msg").style.display   = "none";
  document.getElementById("location").value = "";
  document.getElementById("sqft").value     = "";
  document.getElementById("floor").value    = "";
  ["bedrooms-counter", "bathrooms-counter"].forEach((id) => {
    const el = document.getElementById(id);
    el.dataset.val = 2;
    el.querySelector(".counter-val").textContent = 2;
  });
  const balEl = document.getElementById("balconies-counter");
  balEl.dataset.val = 1;
  balEl.querySelector(".counter-val").textContent = 1;
  document.getElementById("age").value = 5;
  document.getElementById("age-label").textContent = "5 years";
  window.scrollTo({ top: 0, behavior: "smooth" });
}

// ── Init ──────────────────────────────────────────────────────────────────────
loadLocations();
loadModelInfo();
