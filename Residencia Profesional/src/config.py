"""Configuración del análisis eléctrico."""

APP_TITLE = "Análisis eléctrico"

COLUMN_ALIASES = {
    "fecha_hora": ["fecha_hora", "fecha y hora", "fecha", "timestamp", "datetime", "date_time"],
    "factor_potencia": ["factor_potencia", "factor de potencia", "fp", "power_factor", "power factor", "cos phi", "cosphi"],
    "potencia_reactiva": ["potencia_reactiva", "potencia reactiva", "q", "reactive_power", "reactive power", "kvar", "var"],
    "potencia_activa": ["potencia_activa", "potencia activa", "p", "active_power", "active power", "kw", "potencia", "w"],
    "potencia_aparente": ["potencia aparente", "apparent power", "s", "va", "kva"],
    "frecuencia": ["frecuencia", "frequency", "hz"],
    "energia": ["energia", "energy", "kwh"],
    "thd_v": ["thd v", "thd voltaje", "thdv"],
    "thd_i": ["thd i", "thd corriente", "thdi"],
    "voltaje": ["voltaje", "voltage", "v"],
    "corriente": ["corriente", "current", "amperaje", "a"],
    "equipo": ["equipo", "maquina", "máquina", "machine", "machine_id", "equipo_id"],
    "estado": ["estado", "estado_operacion", "estado de operacion", "operating_state", "status"],
    "evento_conocido": ["evento_conocido", "evento conocido", "known_event"],
}

for phase in (1, 2, 3):
    COLUMN_ALIASES[f"voltaje_fase_{phase}"] = [f"v{phase}", f"voltaje fase {phase}"]
    COLUMN_ALIASES[f"corriente_fase_{phase}"] = [f"i{phase}", f"corriente fase {phase}"]
    COLUMN_ALIASES[f"potencia_fase_{phase}"] = [f"p{phase}", f"potencia fase {phase}"]

REQUIRED_COLUMNS = ["factor_potencia", "potencia_reactiva"]
NUMERIC_COLUMNS = [c for c in COLUMN_ALIASES if c not in {"fecha_hora", "equipo", "estado", "evento_conocido"}]

CHUNK_ROWS = 100_000
PREVIEW_ROWS = 200
MAX_GRAPH_POINTS = 1200
ANOMALY_SAMPLE_LIMIT = 10_000
REGRESSION_LIMIT = 30_000

DEFAULT_FP_LIMIT = 0.90
DEFAULT_CONTAMINATION = 0.05
DEFAULT_ROLLING_WINDOW = 5
