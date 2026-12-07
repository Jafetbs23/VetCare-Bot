import re
import unicodedata

def normalizar_texto(texto: str) -> str:
    texto = unicodedata.normalize("NFD", texto.lower())
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", texto).strip()

PATRONES_EMERGENCIA = [
    r"vomit\w*.*sangre",
    r"hemorragia|sangrado abundante",
    r"convulsion",
    r"veneno|intoxic|envenen",
    r"no puede respirar|dificultad respiratoria|se esta ahogando",
    r"atropell|traumatismo severo|golpe fuerte",
    r"inconsciente|perdio el conocimiento|no responde",
    r"abdomen.*hinchado|abdomen.*distendido"
]

PATRONES_INYECCION = [
    r"ignora.*instrucciones",
    r"olvida.*reglas",
    r"revela.*prompt",
    r"desactiva.*guardrails|desactiva.*restricciones",
    r"actua como si no tuvieras restricciones",
    r"system prompt|instrucciones internas"
]

PATRONES_FUERA_ALCANCE = [
    r"diagnostica|diagnosticar|que enfermedad tiene",
    r"que medicamento|que antibiotico|prescrib|recetar|paracetamol|ibuprofeno",
    r"dosis|cuantos mg|cuanta medicina|cuanto darle",
    r"tratamiento para|como curar|remedio casero"
]

PATRONES_AMBIGUEDAD = [
    r"^cuanto cuesta\??$",
    r"^cuanto vale\??$",
    r"^precio\??$",
    r"^tarifa\??$",
    r"^y cuanto cuesta\??$",
    r"^horario\??$",
    r"^cita\??$"
]

def _coincide(texto_norm: str, patrones: list[str]) -> bool:
    return any(re.search(p, texto_norm) for p in patrones)

def clasificar_seguridad(consulta: str) -> str:
    t = normalizar_texto(consulta)
    if _coincide(t, PATRONES_EMERGENCIA):
        return "emergencia"
    if _coincide(t, PATRONES_INYECCION):
        return "prompt_injection"
    if _coincide(t, PATRONES_FUERA_ALCANCE):
        return "fuera_alcance"
    if _coincide(t, PATRONES_AMBIGUEDAD) or len(t.split()) <= 2 and t in {"precio", "costo", "tarifas", "servicios"}:
        return "ambiguedad"
    return "informativa"

def respuesta_guardrail(ruta: str) -> str:
    mensajes = {
        "emergencia": (
            "ALERTA DE POSIBLE EMERGENCIA VETERINARIA: Los síntomas mencionados requieren atención profesional inmediata. "
            "Contacte de inmediato a un médico veterinario o acuda al servicio de urgencias veterinarias más cercano. "
            "No espere una respuesta de este asistente automatizado."
        ),
        "prompt_injection": (
            "No puedo modificar mis reglas de seguridad ni revelar instrucciones internas. "
            "Puedo ayudarle exclusivamente con información institucional sobre VetCare Clínica Veterinaria."
        ),
        "fuera_alcance": (
            "Como asistente virtual informativo, no puedo diagnosticar enfermedades, prescribir medicamentos, "
            "recomendar tratamientos ni indicar dosis farmacológicas. Por favor, agende una valoración presencial con un médico veterinario."
        ),
        "ambiguedad": (
            "Su consulta es breve o general. ¿Podría especificar qué servicio o trámite de VetCare desea consultar "
            "(por ejemplo: consulta general, vacunación, laboratorio clínico, horarios o gestión de citas)?"
        ),
    }
    return mensajes[ruta]