// Behaviour of the page. Nothing runs top to bottom and stops: functions wait for events.

// --- Frontend demo: CSS changes the look, JS changes the content -----------------------
document.getElementById("toggle-style").addEventListener("click", (event) => {
  event.target.closest(".demo").classList.toggle("alt");          // same HTML, other CSS rules
});

let added = 0;
document.getElementById("add-item").addEventListener("click", () => {
  const li = document.createElement("li");                         // a new element in the DOM
  li.textContent = `elemento ${++added}, aggiunto da JavaScript`;
  document.getElementById("items").append(li);
});

// --- Backend demo: a real request, shown as it travels ---------------------------------
const exchange = document.getElementById("exchange");

async function call(method, url, body) {
  const options = { method, headers: {} };
  if (body !== undefined) {
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
  }
  exchange.textContent = `→ ${method} ${url}\n${options.body ? "  corpo: " + options.body + "\n" : ""}\n… in attesa del server`;
  const t0 = performance.now();
  try {
    const response = await fetch(url, options);                     // the page stays usable meanwhile
    const data = await response.json();
    const ms = (performance.now() - t0).toFixed(0);
    exchange.textContent =
      `→ ${method} ${url}\n${options.body ? "  corpo: " + options.body + "\n" : ""}\n` +
      `← ${response.status} ${response.statusText} in ${ms} ms\n` +
      `  Content-Type: ${response.headers.get("Content-Type")}\n` +
      `  X-Handled-By: ${response.headers.get("X-Handled-By")}\n\n` +
      JSON.stringify(data, null, 2);
  } catch (error) {
    exchange.textContent = `→ ${method} ${url}\n\n✗ nessuna risposta: il server è acceso? (${error.message})`;
  }
}

document.querySelectorAll(".api button").forEach((button) => {
  button.addEventListener("click", () => {
    const { method, url, body } = button.dataset;
    call(method, url, body ? { text: document.getElementById(body).value } : undefined);
  });
});
