from __future__ import annotations

from datetime import datetime
from io import BytesIO
import sqlite3
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, CondPageBreak
from .charts import real_vs_predicted_chart


def results_to_excel(clean_df: pd.DataFrame, stats_df: pd.DataFrame, anomalies_df: pd.DataFrame,
                     regression_results=None, cv_results=None, comparison_df=None,
                     model_results=None, quality=None, metadata=None, sheet_rows=1_048_575) -> bytes:
    """Excel por filas y hojas particionadas; solo se genera por petición del usuario."""
    from openpyxl import Workbook
    from openpyxl.cell import WriteOnlyCell
    import numpy as np
    import json
    output = BytesIO()
    workbook = Workbook(write_only=True)
    sheet_rows = min(int(sheet_rows), 1_048_575)
    if sheet_rows < 1:
        raise ValueError('El tamaño de hoja debe ser positivo.')

    def write_frame(frame, name):
        frame = frame.rename(columns={'registro_origen': 'Fila de Excel'})
        for start in range(0, max(1, len(frame)), sheet_rows):
            number = start // sheet_rows + 1
            sheet = workbook.create_sheet((name[:25] + f'_{number}')[:31])
            sheet.freeze_panes = 'A2'
            def cells(values):
                result = []
                for value in values:
                    if pd.isna(value):
                        value = None
                    elif isinstance(value, np.generic):
                        value = value.item()
                    elif isinstance(value, pd.Timestamp):
                        value = value.to_pydatetime()
                    cell = WriteOnlyCell(sheet, value=value)
                    if isinstance(value, str):
                        cell.data_type = 's'  
                    result.append(cell)
                return result
            sheet.append(cells(frame.columns))
            for row in frame.iloc[start:start+sheet_rows].itertuples(index=False, name=None):
                sheet.append(cells(row))
    info = metadata or {}
    write_frame(pd.DataFrame([{'Campo': k, 'Valor': json.dumps(v, ensure_ascii=False, default=str) if isinstance(v, (dict,list)) else str(v)} for k,v in info.items()]), 'Informacion')
    if info.get('ml'):
        from .presentation import anomaly_table
        detector = info['ml']
        write_frame(pd.DataFrame([{'Método': detector['metodo'],
            'Entrenamiento': detector['registros_entrenamiento'],
            'Evaluados': detector['registros_evaluados'], 'No evaluados': detector['registros_no_evaluados'],
            'Anomalías': detector['anomalias'], '% de evaluados': detector['porcentaje_anomalias'],
            'Anomalías con alerta': detector['coincidencias_alerta']}]), 'Resumen_IsolationForest')
        write_frame(anomaly_table(anomalies_df, detector['variables']), 'Anomalias_IF')
    write_frame(stats_df.rename_axis('Variable').reset_index(), 'Estadisticas')
    if not clean_df.empty:
        write_frame(clean_df, 'Datos_procesados')
    if not anomalies_df.empty:
        write_frame(anomalies_df, 'Deteccion_combinada')
    if quality is not None:
        write_frame(quality, 'Incidencias')
    if regression_results is not None:
        write_frame(regression_results, 'Regresion')
    for name, item in (model_results or {}).items():
        prefix = 'XGB' if name == 'XGBoost' else 'MLP'
        write_frame(item['results'], f'Pred_{prefix}_FP_Q')
        for target in ('factor_potencia', 'potencia_reactiva'):
            columns = ['registro_origen', 'fecha_hora', f'{target}_real', f'{target}_predicha',
                       f'{target}_residuo', f'{target}_error_absoluto', f'umbral_error_{target}',
                       f'anomalia_residual_{target}']
            selected = [c for c in columns if c in item['results']]
            write_frame(item['results'][selected], f'Pred_{prefix}_{"FP" if target == "factor_potencia" else "Q"}')
    if cv_results is not None:
        write_frame(cv_results, 'Validacion_temporal')
    if comparison_df is not None:
        write_frame(comparison_df, 'Comparacion_modelos')
    workbook.save(output)
    return output.getvalue()


def build_pdf(stats_df: pd.DataFrame, summary: dict, regression_metrics: dict | None = None,
              models: dict | None = None, metadata: dict | None = None,
              analyzed: pd.DataFrame | None = None) -> bytes:
    """Reporte con la estructura visual de referencia y resultados del motor original."""
    from html import escape
    from reportlab.lib.pagesizes import A4
    from .charts import time_series_chart, power_profile_chart
    from .presentation import statistics_table, variable_label
    import matplotlib.pyplot as plt

    output = BytesIO()
    metadata, models = metadata or {}, models or {}
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Section", parent=styles["Heading2"], fontSize=11,
                              leading=14, spaceBefore=10, spaceAfter=7, keepWithNext=True))
    styles.add(ParagraphStyle(name="Small", parent=styles["BodyText"], fontSize=8.5, leading=11))
    styles.add(ParagraphStyle(name="Cell", parent=styles["BodyText"], fontSize=7.5, leading=9))
    doc = SimpleDocTemplate(output, pagesize=A4, leftMargin=36, rightMargin=36,
                            topMargin=76, bottomMargin=38,
                            title="Reporte de Análisis Eléctrico - PYME Manufacturera")
    width = A4[0] - 72
    story = []

    def paragraph(text):
        story.append(Paragraph(escape(str(text)), styles["Small"]))

    def section(text):
        story.append(Paragraph(text, styles["Section"]))

    def table(rows, widths):
        cells = [[Paragraph(escape(str(c)), styles["Cell"]) for c in row] for row in rows]
        t = Table(cells, colWidths=widths, repeatRows=1, hAlign="LEFT")
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EDF3")),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9AA8B8")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(t)

    def chart(fig, max_height=370):
        buffer = BytesIO()
        fig.savefig(buffer, format="png", dpi=145, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
        buffer.seek(0)
        img = Image(buffer)
        ratio = img.imageHeight / img.imageWidth
        img.drawWidth = min(width, max_height / ratio)
        img.drawHeight = img.drawWidth * ratio
        img.hAlign = "CENTER"
        story.extend([Spacer(1, 7), img])

    def page_decoration(canvas, document):
        canvas.saveState()
        canvas.setFont("Helvetica-Bold", 12)
        canvas.drawCentredString(A4[0]/2, A4[1]-32, "Reporte de Análisis Eléctrico - PYME Manufacturera")
        canvas.setFont("Helvetica-Oblique", 8)
        canvas.drawCentredString(A4[0]/2, A4[1]-47, "Factor de potencia, potencia reactiva y modelado")
        canvas.setFont("Helvetica", 8)
        canvas.drawCentredString(A4[0]/2, 22, f"Página {document.page}")
        canvas.restoreState()

    section("1. Información General del Análisis")
    paragraph(f"Archivo analizado: {metadata.get('archivo', 'No especificado')}")
    paragraph("Identificador SHA-256: " + metadata.get('sha256', 'No disponible'))
    paragraph("Valores y unidades según el archivo. No se verificó la calibración ni la escala del instrumento.")
    paragraph(f"Fecha y hora de ejecución del reporte: {datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %z')}")
    section("2. Mapeo de Columnas Asociadas")
    for item in metadata.get("columnas", []):
        paragraph(f"- {item}")
    section("3. Filtros y Parámetros Utilizados")
    for item in metadata.get("filtros", []) + metadata.get("parametros", []):
        paragraph(f"- {item}")
    cleaning = metadata.get("limpieza", {})
    if cleaning:
        paragraph(f"Filas originales: {cleaning['filas_originales']}; duplicados: {cleaning['duplicados_detectados']}; "
                  f"nulos obligatorios: {cleaning['filas_con_nulos_obligatorios']}; FP fuera de rango: "
                  f"{cleaning['fp_fuera_rango_0_1']}; filas válidas: {cleaning['filas_finales']}.")
    ml_info = metadata.get("ml", {})
    if ml_info:
        paragraph(f"Detector: {ml_info.get('metodo')}. Evaluados: {ml_info.get('registros_evaluados')} de {ml_info.get('registros_totales')}. Registros restantes: no evaluados.")
        paragraph(f"Entrenamiento: {ml_info.get('registros_entrenamiento')}. El ajuste y la detección emplean la misma muestra; no es una prueba supervisada de precisión.")
        paragraph("Variables detector: " + ", ".join(ml_info.get('variables', [])))
        paragraph("Parámetros detector: " + str(ml_info.get('parametros', {})))
    else:
        paragraph("Detección de anomalías: no ejecutada en esta ejecución.")
    paragraph("Los duplicados y ceros se conservan. Las incidencias excluidas del análisis quedan identificadas en la aplicación y en el Excel.")
    if models:
        paragraph("XGBoost y MLP estiman ambos objetivos: factor de potencia y potencia reactiva.")
        paragraph("La estimación utiliza lecturas actuales de P, voltaje y corriente, junto con características de tiempo y mediciones previas de FP/Q. No utiliza FP ni Q actuales como predictores de sus propias estimaciones.")
        paragraph("Los registros se separan cronológicamente en entrenamiento, calibración y prueba final. La imputación y el escalado se ajustan con el tramo de entrenamiento.")
        paragraph("La prueba representa estimación del siguiente registro con lecturas anteriores observadas; no es un pronóstico autónomo de varios pasos.")
        for name, item in models.items():
            paragraph(f"{name}: entrenamiento {item['train_rows']} registros; calibración {item['calibration_rows']} registros; prueba {item['test_rows']} registros.")
            paragraph("Variables predictoras: " + ", ".join(item["features"]))
            for target, threshold in item.get('residual_thresholds', {}).items():
                paragraph(f"Umbral residual de {target}: {threshold['umbral_error_absoluto']:.6g}; cuantil {threshold['cuantil']}; calculado con {threshold['filas_calibracion']} registros de calibración.")
            if any(item.get('convergence_warning', {}).values()):
                paragraph("Advertencia: MLP alcanzó el máximo de iteraciones sin converger en al menos uno de los objetivos.")

    story.append(CondPageBreak(160))
    section("4. Estadísticas Descriptivas y Criterios de Revisión")
    display = statistics_table(stats_df)
    rows = [["Variable", "Promedio", "Desv. Est.", "Mínimo", "Mediana", "Máximo"]]
    rows.extend([[r[0]] + [f"{v:.3f}" for v in r[1:]] for r in display.itertuples(index=False, name=None)])
    table(rows, [153] + [(width-153)/5]*5)
    story.append(Spacer(1, 8))
    paragraph("; ".join(f"{key}: {value}" for key, value in summary.items()) + ".")
    if analyzed is not None and not analyzed.empty:
        low_fp = int(analyzed["alerta_fp"].sum()) if "alerta_fp" in analyzed else 0
        paragraph(f"Registros con bajo factor de potencia: {low_fp} de {len(analyzed)} ({100*low_fp/len(analyzed):.2f}%). "
                  f"Factor de potencia mínimo: {analyzed['factor_potencia'].min():.3f}.")
        paragraph("Gráficas resumidas en un máximo aproximado de 1 200 intervalos: promedio y rango mínimo-máximo. Estadísticas calculadas con todos los registros utilizables.")
        chart(time_series_chart(analyzed, "factor_potencia", metadata.get("limite_fp")))
        chart(power_profile_chart(analyzed))
    if ml_info:
        from .charts import anomaly_scatter_chart
        from .presentation import anomaly_table
        story.append(CondPageBreak(200))
        section("Detección de anomalías con Isolation Forest")
        rows = [["Evaluados", "Anomalías", "% evaluados", "Con alerta eléctrica"],
                [ml_info['registros_evaluados'], ml_info['anomalias'],
                 f"{ml_info['porcentaje_anomalias']:.2f}", ml_info['coincidencias_alerta']]]
        table(rows, [width/4]*4)
        paragraph("Las filas restantes no fueron evaluadas por ML. Naranja: anomalía potencial; azul: no marcado. La gráfica FP frente a Q no muestra todas las variables que pudo utilizar el modelo.")
        if analyzed is not None and analyzed.ml_evaluado.any():
            chart(anomaly_scatter_chart(analyzed, interactive=False), max_height=240)
            details = anomaly_table(analyzed, ml_info.get('variables'), limit=10)
            if not details.empty:
                section("Detalle de anomalías")
                paragraph("Primeras 10 filas marcadas como máximo. El Excel contiene el detalle de todas las anomalías evaluadas y las variables complementarias. FP es adimensional; Q usa la unidad declarada en el archivo.")
                rows = [["Fila de Excel / fecha", "FP", "Q", "Puntaje", "Criterio eléctrico", "Con alerta"]]
                for _, row in details.iterrows():
                    when = str(row['registro_origen'])
                    if 'fecha_hora' in row:
                        when += ' / ' + str(row['fecha_hora'])
                    rows.append([when, f"{row['factor_potencia']:.4f}", f"{row['potencia_reactiva']:.4f}",
                        f"{row['puntaje_anomalia']:.5f}", row.get('criterio_incumplido', 'No disponible'),
                        'Sí' if row.get('coincidencia_alerta_ml', False) else 'No'])
                table(rows, [width*.24, width*.09, width*.11, width*.13, width*.30, width*.13])
        paragraph("La coincidencia entre anomalía y alerta eléctrica no confirma una falla. El puntaje indica rareza relativa para esta ejecución, no gravedad eléctrica.")
    detection_info = metadata.get('deteccion_combinada', {})
    if detection_info and detection_info.get('ejecutada'):
        section("Detección combinada de anomalías")
        paragraph("Métodos: " + ", ".join(detection_info.get('metodos', [])))
        paragraph(detection_info.get('regla', ''))
        paragraph(f"Registros con residuos evaluados: {detection_info.get('registros_con_residuo', 0)}; anomalías residuales: {detection_info.get('anomalias_residuales', 0)}; anomalías combinadas: {detection_info.get('anomalias_combinadas', 0)}.")
        paragraph("La marca combinada significa que al menos uno de los enfoques detectó un comportamiento atípico. La ausencia de marca solo se informa como negativa si ambos métodos fueron ejecutados sobre el registro.")
    if models:
        story.append(CondPageBreak(160))
        section("5. Resultados de Aprendizaje Automático")
        paragraph("Modelos ejecutados: " + ", ".join(models))
        story.append(Spacer(1, 8))
        rows = [["Modelo", "Objetivo", "MAE", "RMSE", "R²"]]
        for name, item in models.items():
            for target, metrics in item['metrics'].items():
                rows.append([name, variable_label(target, metadata.get('unidades', {}))] +
                            [f"{metrics[key]:.4f}" for key in ("MAE", "RMSE", "R2")])
        table(rows, [width*.20, width*.25] + [width*.183]*3)
        for name, item in models.items():
            for target in ('factor_potencia', 'potencia_reactiva'):
                section(f"Gráfica observado frente a estimado: {escape(name)} · {escape(target)}")
                chart(real_vs_predicted_chart(item["results"], name, analyzed, target=target))
    cv = metadata.get("cv", [])
    if cv:
        section("Validación temporal interna")
        paragraph("La validación se ejecutó únicamente en el periodo anterior a la prueba final.")
        rows = [["Modelo", "Objetivo", "División", "MAE", "RMSE", "R²"]]
        for item in cv:
            rows.append([item["Modelo"], item.get('Objetivo', ''), item["fold"],
                         *[f"{item[k]:.4f}" for k in ("MAE", "RMSE", "R2")]])
        table(rows, [width*.17, width*.23, width*.10] + [width*.166]*3)
    story.append(Spacer(1, 9))
    paragraph("Nota técnica: Las alertas y anomalías son apoyo analítico; no constituyen por sí mismas un diagnóstico eléctrico.")
    doc.build(story, onFirstPage=page_decoration, onLaterPages=page_decoration)
    return output.getvalue()



def save_history(db_path: str, filename: str, rows: int, fp_mean: float, q_mean: float,
                 alerts: int, anomalies: int | None, anomaly_method: str, metadata: dict | None = None) -> None:
    from pathlib import Path
    import json
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS analisis (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fecha TEXT NOT NULL,
                archivo TEXT,
                registros INTEGER,
                fp_promedio REAL,
                q_promedio REAL,
                alertas INTEGER,
                anomalias INTEGER,
                metodo_anomalias TEXT
            )
        """)
        columns = {row[1] for row in con.execute("PRAGMA table_info(analisis)")}
        if "contexto_json" not in columns:
            con.execute("ALTER TABLE analisis ADD COLUMN contexto_json TEXT")
        for name, sql_type in {'registros_ml': 'INTEGER', 'registros_entrenamiento_ml': 'INTEGER',
                               'porcentaje_anomalias': 'REAL', 'coincidencias_alerta_ml': 'INTEGER'}.items():
            if name not in columns:
                con.execute(f'ALTER TABLE analisis ADD COLUMN {name} {sql_type}')
        cursor = con.execute("""
            INSERT INTO analisis(fecha, archivo, registros, fp_promedio, q_promedio, alertas, anomalias, metodo_anomalias)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            datetime.now().isoformat(timespec="seconds"), filename, rows, fp_mean, q_mean,
            alerts, anomalies, anomaly_method
        ))
        con.execute("UPDATE analisis SET contexto_json = ? WHERE id = ?",
                    (json.dumps(metadata or {}, ensure_ascii=False, default=str), cursor.lastrowid))
        ml = (metadata or {}).get('ml', {})
        con.execute("""UPDATE analisis SET registros_ml=?, registros_entrenamiento_ml=?,
                       porcentaje_anomalias=?, coincidencias_alerta_ml=? WHERE id=?""",
                    (ml.get('registros_evaluados'), ml.get('registros_entrenamiento'),
                     ml.get('porcentaje_anomalias'), ml.get('coincidencias_alerta'), cursor.lastrowid))
        con.commit()


def read_history(db_path: str) -> pd.DataFrame:
    from pathlib import Path
    if not Path(db_path).exists():
        return pd.DataFrame()
    try:
        with sqlite3.connect(db_path) as con:
            return pd.read_sql_query("SELECT * FROM analisis ORDER BY id DESC LIMIT 100", con)
    except Exception:
        return pd.DataFrame()
