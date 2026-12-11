from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List


@dataclass
class RevisionPullRequest:
    id_pr: str
    grupo: str               # Ej. equipo, módulo o tipo de repositorio
    tuvo_incidencia: int     # 1 = realmente causó bug/incidencia en QA o prod, 0 = sin incidencia
    prob_riesgo: float       # Probabilidad de riesgo estimada por el modelo de IA
    requiere_revision_humana: bool = False


def calcular_metricas_grupo(
    registros: List[RevisionPullRequest],
    umbrales: Dict[str, float],
) -> Dict[str, Dict[str, float]]:
    """Calcula tasa de alerta, detección de fallos reales (TPR) y falsas alarmas (FPR) por grupo."""
    metricas: Dict[str, Dict[str, float]] = {}
    grupos = sorted({r.grupo for r in registros})

    for g in grupos:
        sub = [r for r in registros if r.grupo == g]
        u = umbrales.get(g, 0.50)
        alerta_pred = [1 if r.prob_riesgo >= u else 0 for r in sub]

        total = len(sub)
        tasa_alerta = sum(alerta_pred) / total if total else 0.0

        prs_con_fallo = [i for i, r in enumerate(sub) if r.tuvo_incidencia == 1]
        prs_sin_fallo = [i for i, r in enumerate(sub) if r.tuvo_incidencia == 0]

        tpr = (
            sum(1 for i in prs_con_fallo if alerta_pred[i] == 1) / len(prs_con_fallo)
            if prs_con_fallo else 0.0
        )
        fpr = (
            sum(1 for i in prs_sin_fallo if alerta_pred[i] == 1) / len(prs_sin_fallo)
            if prs_sin_fallo else 0.0
        )

        metricas[g] = {
            "tasa_alerta": round(tasa_alerta, 4),
            "tpr": round(tpr, 4),
            "fpr": round(fpr, 4),
        }

    return metricas


def resumir_disparidades(metricas: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    """Calcula brechas máximas de tasa de alerta (DPD) y cuotas igualadas (EOD)."""
    dp_vals = [m["tasa_alerta"] for m in metricas.values()]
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


def aplicar_gobernanza_code_review(
    registros: List[RevisionPullRequest],
    umbrales: Dict[str, float],
    margen_incertidumbre: float = 0.12,
) -> List[dict]:
    """Marca PRs en zona dudosa para revisión humana y registra auditoría mínima de trazabilidad."""
    traza_auditoria: List[dict] = []
    for r in registros:
        u = umbrales.get(r.grupo, 0.50)
        alerta = 1 if r.prob_riesgo >= u else 0
        r.requiere_revision_humana = abs(r.prob_riesgo - u) <= margen_incertidumbre

        traza_auditoria.append({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "id_pr": r.id_pr,
            "grupo": r.grupo,
            "umbral_aplicado": u,
            "prob_riesgo": r.prob_riesgo,
            "alerta_ia": alerta,
            "tuvo_incidencia": r.tuvo_incidencia,
            "revision_humana": r.requiere_revision_humana,
        })
    return traza_auditoria


def imprimir_reporte_facil(
    titulo: str,
    umbrales: Dict[str, float],
    metricas: Dict[str, Dict[str, float]],
    brechas: Dict[str, float],
) -> None:
    """Imprime un resumen claro del comportamiento del asistente por grupo y sus brechas."""
    print(f"\n{'=' * 64}")
    print(f" {titulo}")
    print(f"{'=' * 64}")
    for grupo, m in metricas.items():
        u = umbrales.get(grupo, 0.50)
        print(f"• {grupo} (umbral de alerta: {u:.2f}):")
        print(f"   - PRs marcados con alerta:          {m['tasa_alerta'] * 100:5.1f}%")
        print(f"   - Fallos reales detectados (TPR):  {m['tpr'] * 100:5.1f}%")
        print(f"   - Falsas alarmas en PRs sanos (FPR): {m['fpr'] * 100:5.1f}%")

    print("-" * 64)
    print(f"• Diferencia en tasa de alerta (DPD):          {brechas['demographic_parity_diff']:.3f}")
    print(f"• Diferencia en aciertos/falsas alarmas (EOD): {brechas['equalized_odds_diff']:.3f}")


def imprimir_traza_humana(traza: List[dict]) -> None:
    """Muestra qué PRs pasan a revisión humana por estar cerca del umbral."""
    casos = [item for item in traza if item["revision_humana"]]
    print(f"\n{'=' * 64}")
    print(f" REVISIÓN HUMANA DE CÓDIGO ({len(casos)} de {len(traza)} PRs)")
    print(f"{'=' * 64}")
    if not casos:
        print("No hubo PRs en zona dudosa para revisión humana.")
        return

    for c in casos:
        alerta_txt = "ALERTA (1)" if c["alerta_ia"] == 1 else "OK (0)"
        real_txt = "CON FALLO (1)" if c["tuvo_incidencia"] == 1 else "SIN FALLO (0)"
        print(
            f"• {c['id_pr']} [{c['grupo']}]: "
            f"riesgo={c['prob_riesgo']:.2f} vs umbral={c['umbral_aplicado']:.2f} "
            f"-> IA={alerta_txt}, Real={real_txt} [ENVIAR A CODE REVIEW]"
        )


def main() -> None:
    prs = [
        RevisionPullRequest("PR-101", "Equipo_Frontend", 1, 0.88),
        RevisionPullRequest("PR-102", "Equipo_Frontend", 1, 0.76),
        RevisionPullRequest("PR-103", "Equipo_Frontend", 0, 0.62),  # Falsa alarma con umbral 0.50
        RevisionPullRequest("PR-104", "Equipo_Frontend", 0, 0.20),
        RevisionPullRequest("PR-105", "Equipo_Frontend", 1, 0.54),
        RevisionPullRequest("PR-201", "Equipo_Backend", 1, 0.58),
        RevisionPullRequest("PR-202", "Equipo_Backend", 1, 0.44),   # Fallo real no alertado con 0.50
        RevisionPullRequest("PR-203", "Equipo_Backend", 0, 0.18),
        RevisionPullRequest("PR-204", "Equipo_Backend", 0, 0.31),
        RevisionPullRequest("PR-205", "Equipo_Backend", 1, 0.49),
    ]

    # 1. Evaluación inicial con umbral uniforme de 0.50
    umbrales_base = {"Equipo_Frontend": 0.50, "Equipo_Backend": 0.50}
    metricas_antes = calcular_metricas_grupo(prs, umbrales_base)
    brechas_antes = resumir_disparidades(metricas_antes)
    imprimir_reporte_facil(
        "ANTES DEL AJUSTE (umbral uniforme 0.50)",
        umbrales_base,
        metricas_antes,
        brechas_antes,
    )

    # 2. Calibración de umbrales por grupo para equilibrar alertas y detección de fallos
    umbrales_ajustados = {"Equipo_Frontend": 0.60, "Equipo_Backend": 0.42}
    metricas_despues = calcular_metricas_grupo(prs, umbrales_ajustados)
    brechas_despues = resumir_disparidades(metricas_despues)
    imprimir_reporte_facil(
        "DESPUÉS DEL AJUSTE (umbrales calibrados por grupo)",
        umbrales_ajustados,
        metricas_despues,
        brechas_despues,
    )

    # 3. Supervisión humana y registro auditable sin exponer código o datos sensibles extra
    traza = aplicar_gobernanza_code_review(prs, umbrales_ajustados)
    imprimir_traza_humana(traza)


if __name__ == "__main__":
    main()