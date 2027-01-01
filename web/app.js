// The page has three jobs:
// 1. Send the apartment to /api/cities and draw the cities on the map.
// 2. Make the cities above the budget pale. This needs no new request.
// 3. Send a clicked point to /api/estimate and show the result.

const COLORS = ["#2f6fb0", "#3a9fa5", "#e0b13a", "#dd6b2f", "#a3243c"];
const LOWEST_RENT = 600;
const HIGHEST_RENT = 3000;
const EFFECT_NAMES = {
  location: "Location", square_feet: "Size", bedrooms: "Bedrooms",
  bathrooms: "Bathrooms", amenities: "Amenities", pets: "Pets",
};

const form = document.getElementById("home");
const statusText = document.getElementById("status");
const result = document.getElementById("result");

const map = L.map("map", { preferCanvas: true, minZoom: 3, zoomSnap: 0.5 });
map.fitBounds([[25, -124.5], [49, -67]]); // the United States without Alaska and Hawaii
L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
  attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
  maxZoom: 18,
}).addTo(map);
const cityLayer = L.layerGroup().addTo(map);
const listingLayer = L.layerGroup().addTo(map);

let cities = [];
let selected = null; // the clicked point: { latitude, longitude, name }

function dollars(value) {
  return "$" + Math.round(value).toLocaleString("en-US");
}

// Dark in the light mode and light in the dark mode.
function textColor() {
  return getComputedStyle(document.body).color;
}

// Mix the two nearest colours of the scale.
function rentColor(rent) {
  const share = Math.min(1, Math.max(0, (rent - LOWEST_RENT) / (HIGHEST_RENT - LOWEST_RENT)));
  const position = share * (COLORS.length - 1);
  const index = Math.min(COLORS.length - 2, Math.floor(position));
  const mix = position - index;
  const channels = [1, 3, 5].map((start) => {
    const from = parseInt(COLORS[index].slice(start, start + 2), 16);
    const to = parseInt(COLORS[index + 1].slice(start, start + 2), 16);
    return Math.round(from + mix * (to - from));
  });
  return `rgb(${channels.join(", ")})`;
}

function readHome() {
  const data = new FormData(form);
  return {
    square_feet: Number(data.get("square_feet")),
    bedrooms: Number(data.get("bedrooms")),
    bathrooms: Number(data.get("bathrooms")),
    cats: data.has("cats"),
    dogs: data.has("dogs"),
    amenities: data.getAll("amenities"),
  };
}

async function post(address, body) {
  const response = await fetch(address, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const answer = await response.json();
  if (!response.ok) {
    throw new Error(typeof answer.detail === "string" ? answer.detail : "Please check the values in the form.");
  }
  return answer;
}

// 1. Cities
async function updateCities() {
  if (!form.checkValidity()) {
    statusText.textContent = "Please check the values in the form.";
    return;
  }
  try {
    cities = await post("api/cities", readHome());
    drawCities();
  } catch (error) {
    statusText.textContent = "The rents could not be loaded. Please try again.";
  }
}

// 2. Budget
function drawCities() {
  const budget = Number(form.elements.budget.value) || Infinity;
  cityLayer.clearLayers();
  for (const city of cities) {
    const affordable = city.rent <= budget;
    L.circleMarker([city.latitude, city.longitude], {
      radius: 6, weight: 1, color: "#ffffff", fillColor: rentColor(city.rent),
      fillOpacity: affordable ? 0.95 : 0.2, opacity: affordable ? 1 : 0.3,
      bubblingMouseEvents: false, // a click on a city must not also count as a click on the map
    })
      .bindTooltip(`${city.city}, ${city.state}: ${dollars(city.rent)}`)
      .on("click", () => select(city.latitude, city.longitude, `${city.city}, ${city.state}`))
      .addTo(cityLayer);
  }
  const count = cities.filter((city) => city.rent <= budget).length;
  document.getElementById("city-count").textContent = cities.length;
  statusText.textContent = `${count} of ${cities.length} cities are within your budget`;
}

// 3. Details of one point
function select(latitude, longitude, name) {
  selected = { latitude, longitude, name };
  updateResult();
}

async function updateResult() {
  if (!selected || !form.checkValidity()) return;
  const point = selected;
  const message = document.getElementById("message");
  const details = document.getElementById("details");
  document.getElementById("place").textContent = point.name;
  message.textContent = "Loading...";
  details.hidden = true;
  result.hidden = false;
  listingLayer.clearLayers();
  try {
    const answer = await post("api/estimate", { ...readHome(), latitude: point.latitude, longitude: point.longitude });
    if (point !== selected) return; // another point was clicked while this one was loading
    message.textContent = "";
    showResult(answer);
    details.hidden = false;
  } catch (error) {
    if (point === selected) message.textContent = error.message;
  }
}

function showResult(answer) {
  document.getElementById("rent").textContent = `${dollars(answer.rent)} / month`;
  document.getElementById("range").textContent = `90% range: ${dollars(answer.low)} to ${dollars(answer.high)}`;
  document.getElementById("average").textContent = dollars(answer.average_rent);

  const effects = document.getElementById("effects");
  effects.replaceChildren();
  for (const effect of answer.effects) {
    const row = addRow(effects, [EFFECT_NAMES[effect.name], `${effect.percent > 0 ? "+" : ""}${effect.percent.toFixed(1)}%`]);
    row.lastChild.className = effect.percent > 0 ? "up" : "down";
  }

  const similar = document.getElementById("similar");
  similar.replaceChildren();
  if (answer.similar_listings.length === 0) {
    addRow(similar, ["No listings within 25 km."]);
    return;
  }
  addRow(similar, ["Rent", "Size", "Bed", "Bath", "Distance"], "th");
  for (const listing of answer.similar_listings) {
    addRow(similar, [
      dollars(listing.price), `${listing.square_feet} sq ft`, listing.bedrooms, listing.bathrooms, `${listing.distance_km} km`,
    ]);
    L.circleMarker([listing.latitude, listing.longitude], { radius: 9, weight: 2, color: textColor(), fill: false, interactive: false }).addTo(listingLayer);
  }
}

function addRow(table, values, tag = "td") {
  const row = table.insertRow();
  for (const value of values) {
    const cell = document.createElement(tag);
    cell.textContent = value;
    row.append(cell);
  }
  return row;
}

function closeResult() {
  selected = null;
  result.hidden = true;
  listingLayer.clearLayers();
}

// Events
let timer;
form.addEventListener("input", (event) => {
  if (event.target.name === "budget") {
    drawCities();
    return;
  }
  // Wait until the user stops typing, so that not every key sends a request.
  clearTimeout(timer);
  timer = setTimeout(() => {
    updateCities();
    updateResult();
  }, 300);
});
form.addEventListener("submit", (event) => event.preventDefault());
map.on("click", (event) => {
  const point = event.latlng.wrap();
  select(point.lat, point.lng, `${point.lat.toFixed(2)}, ${point.lng.toFixed(2)}`);
});
document.getElementById("close").addEventListener("click", closeResult);

const modeButton = document.getElementById("mode");
function setMode(dark) {
  document.documentElement.classList.toggle("dark", dark);
  modeButton.textContent = dark ? "Light" : "Dark";
  listingLayer.eachLayer((circle) => circle.setStyle({ color: textColor() }));
}
modeButton.addEventListener("click", () => setMode(!document.documentElement.classList.contains("dark")));
setMode(window.matchMedia("(prefers-color-scheme: dark)").matches);

updateCities();
