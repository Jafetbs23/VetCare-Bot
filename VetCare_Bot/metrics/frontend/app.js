const API_BASE = "/api";
let sessionId = generarSessionId();

const chatMessages = document.getElementById("chat-messages");
const chatForm = document.getElementById("chat-form");
const userInput = document.getElementById("user-input");
const btnSend = document.getElementById("btn-send");
const btnReset = document.getElementById("btn-reset");
const loadingIndicator = document.getElementById("loading-indicator");
const statusIndicator = document.getElementById("status-indicator");

function generarSessionId() {
  return "sess-" + Math.random().toString(36).substring(2, 10);
}

async function verificarEstado() {
  try {
    const res = await fetch(`${API_BASE}/health`);
    const data = await res.json();
    statusIndicator.textContent = `En línea (${data.total_chunks} fragmentos)`;
  } catch {
    statusIndicator.textContent = "Sin conexión con API";
    statusIndicator.style.background = "#fee2e2";
    statusIndicator.style.color = "#991b1b";
  }
}

function agregarMensaje({ autor, texto, tipo = "bot", fuentes = [], latencia = null, ruta = "" }) {
  const article = document.createElement("article");
  article.classList.add("message");

  if (tipo === "user") {
    article.classList.add("user-message");
  } else if (ruta === "emergencia") {
    article.classList.add("emergency-message");
    article.setAttribute("role", "alert");
  } else {
    article.classList.add("bot-message");
  }

  const meta = document.createElement("div");
  meta.className = "message-meta";
  meta.textContent = latencia ? `${autor} • ${latencia} ms` : autor;

  const body = document.createElement("div");
  body.className = "message-body";
  body.textContent = texto;

  article.appendChild(meta);
  article.appendChild(body);

  // Renderizar trazabilidad de fuentes documentales (RF-05)
  if (fuentes && fuentes.length > 0) {
    const details = document.createElement("details");
    details.className = "sources-box";

    const summary = document.createElement("summary");
    summary.textContent = `Ver fuentes documentales (${fuentes.length})`;
    details.appendChild(summary);

    fuentes.forEach((f) => {
      const item = document.createElement("div");
      item.className = "source-item";
      item.innerHTML = `<strong>${f.doc_id}</strong> (${f.categoria} | relevancia: ${f.score})<br>${f.extracto}`;
      details.appendChild(item);
    });

    article.appendChild(details);
  }

  chatMessages.appendChild(article);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

async function enviarConsulta(mensaje) {
  if (!mensaje.trim()) return;

  agregarMensaje({ autor: "Usted", texto: mensaje, tipo: "user" });
  userInput.value = "";
  btnSend.disabled = true;
  loadingIndicator.classList.remove("hidden");

  try {
    const response = await fetch(`${API_BASE}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId, message: mensaje }),
    });

    if (!response.ok) throw new Error("Error en la respuesta del servidor");

    const data = await response.json();
    const etiquetaRuta = data.es_emergencia
      ? "PROTOCOLO DE EMERGENCIA"
      : `VetCare AI (${data.ruta.toUpperCase()})`;

    agregarMensaje({
      autor: etiquetaRuta,
      texto: data.respuesta,
      tipo: "bot",
      fuentes: data.fuentes,
      latencia: data.latencia_ms,
      ruta: data.ruta,
    });
  } catch (error) {
    agregarMensaje({
      autor: "Sistema",
      texto: "No fue posible procesar su consulta en este momento. Por favor, contacte directamente con recepción.",
      tipo: "bot",
    });
  } finally {
    loadingIndicator.classList.add("hidden");
    btnSend.disabled = false;
    userInput.focus();
  }
}

chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  enviarConsulta(userInput.value);
});

document.querySelectorAll(".chip").forEach((btn) => {
  btn.addEventListener("click", () => {
    enviarConsulta(btn.getAttribute("data-query"));
  });
});

btnReset.addEventListener("click", async () => {
  await fetch(`${API_BASE}/session/${sessionId}/reset`, { method: "POST" });
  sessionId = generarSessionId();
  chatMessages.innerHTML = "";
  agregarMensaje({
    autor: "VetCare AI • Nueva Sesión",
    texto: "Conversación reiniciada. ¿En qué información institucional puedo ayudarle?",
    tipo: "bot",
  });
});

verificarEstado();