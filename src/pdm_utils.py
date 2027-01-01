"""Utilidades PdM: umbrales absolutos y veto CRÍTICO fuera del modelo."""
UMBRALES = {
    "vibracion_mm_s": (4.5, 7.1),
    "temp_balero_c": (70.0, 85.0),
    "desequilibrio_pct": (5.0, 10.0),
}

def clasificar(variable: str, valor: float) -> str:
    """OK / REVISAR / CRÍTICO según umbrales absolutos de la ruta."""
    revisar, critico = UMBRALES[variable]
    if valor >= critico:
        return "CRÍTICO"
    if valor >= revisar:
        return "REVISAR"
    return "OK"

def veto_critico(medicion: dict) -> bool:
    """True si alguna variable dispara el veto: índice de salud = 0."""
    return any(clasificar(v, medicion[v]) == "CRÍTICO" for v in UMBRALES if v in medicion)
