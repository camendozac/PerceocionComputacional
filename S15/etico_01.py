from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List


@dataclass
class PrediccionAuditoria:
    id_muestra: str
    grupo: str          # Ej. subgrupo demográfico o condición de captura
    y_real: int         # 1 = evento/objeto presente real, 0 = ausente real
    prob_modelo: float  # Confianza o probabilidad predicha por el modelo
    requiere_revision_humana: bool = False


def calcular_metricas_grupo(
    registros: List[PrediccionAuditoria],
    umbrales: Dict[str, float],
) -> Dict[str, Dict[str, float]]:
    """Calcula tasa positiva (DP), tasa de verdaderos positivos (TPR) y falsos positivos (FPR) por grupo."""
    metricas: Dict[str, Dict[str, float]] = {}
    grupos = sorted({r.grupo for r in registros})

    for g in grupos:
        sub = [r for r in registros if r.grupo == g]
        u = umbrales.get(g, 0.50)
        y_pred = [1 if r.prob_modelo >= u else 0 for r in sub]

        total = len(sub)
        tasa_positiva = sum(y_pred) / total if total else 0.0

        positivos_reales = [i for i, r in enumerate(sub) if r.y_real == 1]
        negativos_reales = [i for i, r in enumerate(sub) if r.y_real == 0]

        tpr = (
            sum(1 for i in positivos_reales if y_pred[i] == 1) / len(positivos_reales)
            if positivos_reales else 0.0
        )
        fpr = (
            sum(1 for i in negativos_reales if y_pred[i] == 1) / len(negativos_reales)
            if negativos_reales else 0.0
        )

        metricas[g] = {
            "tasa_positiva": round(tasa_positiva, 4),
            "tpr": round(tpr, 4),
            "fpr": round(fpr, 4),
        }

    return metricas


def resumir_disparidades(metricas: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    """Calcula brechas máximas de paridad demográfica (DPD) y cuotas igualadas (EOD)."""
    dp_vals = [m["tasa_positiva"] for m in metricas.values()]
    tpr_vals = [m["tpr"] for m in metricas.values()]
    fpr_vals = [m["fpr"] for m in metricas.values()]

    dpd = max(dp_vals) - min(dp_vals) if dp_vals else 0.0
    eod = max(
        max(tpr_vals) - min(tpr_vals) if tpr_vals else 0.0,
        max(fpr_vals) - min(fpr_vals) if fpr_vals else 0.0,
    )
    return {
        "demographic_parity_diff": round(dpd, 4),
        "equalized_odds_diff": round(eod, 4),
    }


def aplicar_gobernanza_y_trazabilidad(
    registros: List[PrediccionAuditoria],
    umbrales: Dict[str, float],
    margen_incertidumbre: float = 0.12,
) -> List[dict]:
    """Marca casos dudosos para revisión humana y genera registro auditable sin guardar imagen cruda."""
    traza_auditoria: List[dict] = []
    for r in registros:
        u = umbrales.get(r.grupo, 0.50)
        pred = 1 if r.prob_modelo >= u else 0
        r.requiere_revision_humana = abs(r.prob_modelo - u) <= margen_incertidumbre

        traza_auditoria.append({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "id_muestra": r.id_muestra,
            "grupo": r.grupo,
            "umbral_aplicado": u,
            "prob_modelo": r.prob_modelo,
            "prediccion": pred,
            "y_real": r.y_real,
            "revision_humana": r.requiere_revision_humana,
        })
    return traza_auditoria


def imprimir_reporte_facil(
    titulo: str,
    umbrales: Dict[str, float],
    metricas: Dict[str, Dict[str, float]],
    brechas: Dict[str, float],
) -> None:
    """Imprime un resumen claro y comprensible por grupo y brechas de equidad."""
    print(f"\n{'=' * 62}")
    print(f" {titulo}")
    print(f"{'=' * 62}")
    for grupo, m in metricas.items():
        u = umbrales.get(grupo, 0.50)
        print(f"• {grupo} (umbral: {u:.2f}):")
        print(f"   - Predicción positiva ('sí'): {m['tasa_positiva'] * 100:5.1f}%")
        print(f"   - Aciertos en casos reales (TPR): {m['tpr'] * 100:5.1f}%")
        print(f"   - Falsas alarmas (FPR): {m['fpr'] * 100:5.1f}%")

    print("-" * 62)
    print(f"• Brecha de tasa positiva (DPD): {brechas['demographic_parity_diff']:.3f}")
    print(f"• Brecha de aciertos/errores (EOD): {brechas['equalized_odds_diff']:.3f}")


def imprimir_traza_humana(traza: List[dict]) -> None:
    """Muestra qué casos se envían a revisión humana y por qué."""
    casos = [item for item in traza if item["revision_humana"]]
    print(f"\n{'=' * 62}")
    print(f" SUPERVISIÓN HUMANA Y TRAZABILIDAD ({len(casos)} de {len(traza)} casos)")
    print(f"{'=' * 62}")
    if not casos:
        print("No hubo casos en zona dudosa para revisión humana.")
        return

    for c in casos:
        estado_pred = "SÍ (1)" if c["prediccion"] == 1 else "NO (0)"
        estado_real = "SÍ (1)" if c["y_real"] == 1 else "NO (0)"
        print(
            f"• Muestra {c['id_muestra']} [{c['grupo']}]: "
            f"confianza={c['prob_modelo']:.2f} vs umbral={c['umbral_aplicado']:.2f} "
            f"-> pred={estado_pred}, real={estado_real} [REVISAR]"
        )


def main() -> None:
    datos = [
        PrediccionAuditoria("m01", "Grupo_A", 1, 0.88),
        PrediccionAuditoria("m02", "Grupo_A", 1, 0.76),
        PrediccionAuditoria("m03", "Grupo_A", 0, 0.62),
        PrediccionAuditoria("m04", "Grupo_A", 0, 0.20),
        PrediccionAuditoria("m05", "Grupo_A", 1, 0.54),
        PrediccionAuditoria("m06", "Grupo_B", 1, 0.58),
        PrediccionAuditoria("m07", "Grupo_B", 1, 0.44),
        PrediccionAuditoria("m08", "Grupo_B", 0, 0.18),
        PrediccionAuditoria("m09", "Grupo_B", 0, 0.31),
        PrediccionAuditoria("m10", "Grupo_B", 1, 0.49),
    ]

    # 1. Evaluación inicial con umbral único de 0.50
    umbrales_base = {"Grupo_A": 0.50, "Grupo_B": 0.50}
    metricas_antes = calcular_metricas_grupo(datos, umbrales_base)
    brechas_antes = resumir_disparidades(metricas_antes)
    imprimir_reporte_facil(
        "ANTES DEL AJUSTE (umbral uniforme 0.50)",
        umbrales_base,
        metricas_antes,
        brechas_antes,
    )

    # 2. Ajuste de umbral por grupo para reducir disparidades
    umbrales_ajustados = {"Grupo_A": 0.60, "Grupo_B": 0.42}
    metricas_despues = calcular_metricas_grupo(datos, umbrales_ajustados)
    brechas_despues = resumir_disparidades(metricas_despues)
    imprimir_reporte_facil(
        "DESPUÉS DEL AJUSTE (umbrales calibrados por grupo)",
        umbrales_ajustados,
        metricas_despues,
        brechas_despues,
    )

    # 3. Gobernanza, revisión humana y registro de auditoría
    traza = aplicar_gobernanza_y_trazabilidad(datos, umbrales_ajustados)
    imprimir_traza_humana(traza)


if __name__ == "__main__":
    main()