"""Interfaz"""
from __future__ import annotations
from html import escape
from datetime import time as clock_time
from pathlib import Path
import hashlib
import json
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from src.analysis import apply_electrical_rules, descriptive_statistics
from src.charts import (
    correlation_chart, prepare_interactive_view, interactive_time_series_chart,
    interactive_power_profile_chart, interactive_prediction_chart,
    INTERACTIVE_POINT_LIMIT, PLOTLY_CONFIG,
)
from src.presentation import statistics_table, VARIABLE_LABELS, variable_label, anomaly_table
from src.config import (APP_TITLE, DEFAULT_CONTAMINATION, DEFAULT_FP_LIMIT, DEFAULT_ROLLING_WINDOW,
                        ANOMALY_SAMPLE_LIMIT, REGRESSION_LIMIT, PREVIEW_ROWS)
from src.data_io import detect_columns, detect_candidates, read_uploaded_file, measurement_units
from src.charts import anomaly_scatter_chart
from src.ml_models import (chronological_prediction, combine_anomaly_flags, detect_anomalies,
                            time_series_cv, TARGETS, RESIDUAL_QUANTILE)
from src.processing import add_time_features, clean_data, data_quality_summary
from src.reporting import build_pdf, read_history, results_to_excel, save_history

ROOT = Path(__file__).parent
DB_PATH = str(ROOT / 'output' / 'historial.db')
PAGES = ['Inicio', 'Carga de datos', 'Análisis eléctrico', 'Aprendizaje automático', 'Reportes', 'Historial']
LABELS = {'fecha_hora': 'Fecha y hora', **VARIABLE_LABELS, 'equipo': 'Equipo / máquina',
          'estado': 'Estado de operación', 'evento_conocido': 'Evento conocido (solo pruebas)'}
LABELS['factor_potencia'] += ' *'
LABELS['potencia_reactiva'] += ' *'
DATE_MODES = ['ISO / año-mes-día', 'Día/mes/año', 'Mes/día/año']


def init_state():
    defaults = {'raw': None, 'filename': None, 'detected': {}, 'mapping': {}, 'file_digest': None,
                'validation': None, 'uploader_key': 0, 'regression': None, 'cv': None,
                'analysis': None, 'analysis_signature': None, 'pdf': None, 'excel': None,
                'regression_options': ('XGBoost y MLP', .25, REGRESSION_LIMIT, RESIDUAL_QUANTILE),
                'date_mode': DATE_MODES[0], 'decimal': '.', 'load_error': None}
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)
    if len(st.session_state.get('regression_options', ())) != 4:
        st.session_state.regression_options = defaults['regression_options']


def invalidate():
    for key in ['analysis', 'analysis_signature', 'validation', 'regression', 'cv', 'pdf', 'excel']:
        st.session_state[key] = None


def clear_upload():
    invalidate()
    for key in ['raw', 'filename', 'file_digest', 'load_error']:
        st.session_state[key] = None
    st.session_state.mapping = {}
    st.session_state.detected = {}
    st.session_state.uploader_key += 1
    for key in list(st.session_state):
        if key.startswith('map_'):
            del st.session_state[key]


def load_upload(uploaded, separator=None, encoding='utf-8-sig', decimal='.'):
    digest = hashlib.sha256()
    uploaded.seek(0)
    while chunk := uploaded.read(1024*1024):
        digest.update(chunk)
    uploaded.seek(0)
    raw = read_uploaded_file(uploaded, uploaded.name, separator, encoding, decimal)
    invalidate()
    st.session_state.raw = raw
    st.session_state.filename = uploaded.name
    st.session_state.file_digest = digest.hexdigest()
    st.session_state.detected = detect_columns(raw)
    st.session_state.mapping = dict(st.session_state.detected)
    st.session_state.decimal = decimal
    st.session_state.date_mode = DATE_MODES[0]
    st.session_state.load_error = None
    for key in list(st.session_state):
        if key.startswith('map_'):
            del st.session_state[key]

def apply_appearance() -> None:
    dark = True
    bg, panel, field, text, muted, border, accent = ("#101820", "#17232e", "#21313e", "#eef4f7", "#b4c5d1", "#364c5d", "#70d5c5")
    st.html(f"""
    <style>
    :root {{ --rv-bg:{bg}; --rv-panel:{panel}; --rv-field:{field}; --rv-text:{text};
      --rv-muted:{muted}; --rv-border:{border}; --rv-accent:{accent}; }}
    .stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stHeader"]
      {{ background:var(--rv-bg); color:var(--rv-text); color-scheme:{'dark' if dark else 'light'}; }}
    [data-testid="stSidebar"] {{ background:var(--rv-panel); border-right:1px solid var(--rv-border); }}
    .stApp h1,.stApp h2,.stApp h3,.stApp p,.stApp label,.stApp li,
      [data-testid="stWidgetLabel"],[data-testid="stMarkdownContainer"] {{ color:var(--rv-text); }}
    .stApp h1 {{ font-size:3rem; letter-spacing:-.07rem; margin-bottom:.1rem; }}
    .stApp h2 {{ font-size:1.65rem; }} .stApp h3 {{ font-size:1.15rem; }}
    [data-testid="stCaptionContainer"] p {{ color:var(--rv-muted); }}
    [data-testid="stMainBlockContainer"] {{ max-width:1240px; padding-top:2.4rem; }}
    [data-testid="stMetric"] {{ background:var(--rv-panel); border:1px solid var(--rv-border);
      padding:18px; border-radius:12px; border-top:3px solid var(--rv-accent); }}
    [data-testid="stMetricValue"] {{ color:var(--rv-text); }}
    [data-baseweb="select"] > div,[data-baseweb="input"],[data-testid="stFileUploaderDropzone"]
      {{ background:var(--rv-field); color:var(--rv-text); border-color:var(--rv-border); }}
    [data-baseweb="select"] *,[data-baseweb="popover"] *,[data-baseweb="menu"] * {{ color:var(--rv-text); }}
    [data-baseweb="popover"] > div,[role="listbox"],[role="option"] {{ background:var(--rv-panel); }}
    [role="option"]:hover {{ background:var(--rv-field); }}
    .stApp button {{ background:var(--rv-panel); color:var(--rv-text); border:1px solid var(--rv-border); border-radius:9px; }}
    .stApp button p {{ color:inherit; }} .stApp button:hover {{ border-color:var(--rv-accent); color:var(--rv-accent); }}
    .stApp button[kind="primary"] {{ background:var(--rv-accent); color:{'#102c28' if dark else '#ffffff'}; border-color:var(--rv-accent); }}
    [data-testid="stAlert"] {{ background:var(--rv-panel); border:1px solid var(--rv-border); color:var(--rv-text); }}
    [data-testid="stAlert"]:has([data-testid="stAlertContentError"]) {{ border-left:4px solid #d85b67; }}
    [data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) {{ border-left:4px solid #c89a39; }}
    .rv-hero {{ padding:0 0 18px; border-bottom:1px solid var(--rv-border); margin-bottom:18px; }}
    .rv-kicker,.rv-card .rv-number {{ color:var(--rv-accent); font-weight:700; font-size:.85rem; }}
    .rv-description,.rv-card p {{ color:var(--rv-muted); line-height:1.65; }}
    .rv-card {{ background:var(--rv-panel); border:1px solid var(--rv-border); border-radius:14px; padding:22px; min-height:150px; height:100%; }}
    .rv-card h3 {{ margin:12px 0 8px; }} .rv-card p {{ margin:0; }}
    .rv-status {{ background:var(--rv-panel); border-left:4px solid var(--rv-accent); border-radius:8px; padding:14px 18px; margin:10px 0 18px; }}
    .rv-status small {{ display:block; color:var(--rv-muted); margin-top:5px; }}
    .rv-table {{ overflow:auto; max-height:440px; border:1px solid var(--rv-border); border-radius:10px; }}
    .rv-table table {{ border-collapse:collapse; width:100%; color:var(--rv-text); font-size:.88rem; background:var(--rv-panel); }}
    .rv-table th,.rv-table td {{ padding:11px 14px; border-bottom:1px solid var(--rv-border); text-align:left; white-space:nowrap; }}
    .rv-table th {{ background:var(--rv-field); position:sticky; top:0; font-weight:600; }}
    .rv-table tr:hover td {{ background:var(--rv-field); }}
    .rv-statistics table {{ background:#0E1117; }}
    .rv-statistics th {{ background:#171E29; color:#A9B6C6; font-weight:400; }}
    .rv-statistics td,.rv-statistics th {{ border:1px solid #303640; }}
    .rv-statistics td:not(:first-child) {{ text-align:right; }}
    </style>
    """)



def show_table(frame, statistics=False):
    css_class = 'rv-table rv-statistics' if statistics else 'rv-table'
    st.html(f'<div class="{css_class}">' + frame.head(PREVIEW_ROWS).to_html(index=False, escape=True, border=0) + '</div>')


def draw(fig):
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


def draw_interactive(fig, key):
    st.plotly_chart(fig, key='plot_'+key, theme=None, width='stretch', config=PLOTLY_CONFIG)


def reset_plot_period(context, token, defaults):
    """Restablece datos del periodo completo y también el zoom visual."""
    state = st.session_state.plot_windows[context]
    state['bounds'] = {}
    state['revision'] += 1
    for field, value in defaults.items():
        st.session_state[f'period_{context}_{token}_{field}'] = value


def plot_period_controls(source, context):
    """Selector visual independiente: nunca modifica entradas ni resultados del análisis."""
    st.html('''<style>
    [class*="st-key-period_"] [data-baseweb="input"],
    [class*="st-key-period_"] input {
        background: #21313e !important; color: #eef4f7 !important;
        -webkit-text-fill-color: #eef4f7 !important; caret-color: #70d5c5;
    }
    </style>''')
    windows = st.session_state.setdefault('plot_windows', {})
    signature = str(st.session_state.get('analysis_signature'))
    if context == 'predicciones':
        signature += repr(st.session_state.get('regression_options'))
    signature += f'|{len(source)}|{context}'
    token = hashlib.sha256(signature.encode()).hexdigest()[:16]
    if context not in windows or windows[context]['token'] != token:
        windows[context] = {'token': token, 'bounds': {}, 'revision': 0}
    state = windows[context]
    dates = 'fecha_hora' in source and source.fecha_hora.notna().any()
    if source.empty:
        return {}, token
    if dates:
        first = source.fecha_hora.min().floor('s')
        last = source.fecha_hora.max().ceil('s')
        defaults = {'start_date':first.date(), 'start_time':first.time().isoformat(timespec='seconds'),
                    'end_date':last.date(), 'end_time':last.time().isoformat(timespec='seconds')}
    else:
        defaults = {'first_record':1, 'last_record':len(source)}
    prefix = f'period_{context}_{token}_'
    form_defaults = dict(defaults)
    if state['bounds']:
        if dates:
            left, right = state['bounds']['start'], state['bounds']['end']
            form_defaults.update(start_date=left.date(), start_time=left.time().isoformat(),
                                 end_date=right.date(), end_time=right.time().isoformat())
        else:
            form_defaults.update(first_record=state['bounds']['positions'][0],
                                 last_record=state['bounds']['positions'][1])
    for field,value in form_defaults.items():
        st.session_state.setdefault(prefix+field,value)
    st.markdown('**Periodo de las gráficas**')
    st.caption('Arrastra para acercar la vista mostrada o usa la rueda. Para recuperar más detalle del archivo, '
               'elige el periodo y pulsa Cargar periodo. El selector inferior de Plotly solo mueve la vista ya cargada.')
    st.button('Volver al periodo completo', key=prefix+'reset',
              on_click=reset_plot_period, args=(context, token, defaults))
    with st.form(prefix+'form'):
        if dates:
            a,b,c,d=st.columns(4)
            start_date=a.date_input('Fecha inicial',min_value=first.date(),max_value=last.date(),key=prefix+'start_date',format='DD/MM/YYYY')
            start_time=b.text_input('Hora inicial (HH:MM:SS)',key=prefix+'start_time')
            end_date=c.date_input('Fecha final',min_value=first.date(),max_value=last.date(),key=prefix+'end_date',format='DD/MM/YYYY')
            end_time=d.text_input('Hora final (HH:MM:SS)',key=prefix+'end_time')
        else:
            a,b=st.columns(2)
            first_record=a.number_input('Primera posición del conjunto validado',min_value=1,max_value=len(source),key=prefix+'first_record',step=1)
            last_record=b.number_input('Última posición del conjunto validado',min_value=1,max_value=len(source),key=prefix+'last_record',step=1)
        apply=st.form_submit_button('Cargar periodo')
    if apply:
        if dates:
            try:
                first_time=clock_time.fromisoformat(start_time.strip())
                last_time=clock_time.fromisoformat(end_time.strip())
                if first_time.tzinfo or last_time.tzinfo:
                    raise ValueError('Usa la hora local sin zona horaria.')
                start=pd.Timestamp.combine(start_date,first_time)
                end=pd.Timestamp.combine(end_date,last_time)
            except ValueError:
                st.error('Escribe horas válidas, por ejemplo 14:30:00. Se conserva la vista anterior.')
                return state['bounds'], f"{token}:{state['revision']}"
            valid=start<=end
            proposed={'start':start,'end':end}
        else:
            valid=first_record<=last_record
            proposed={'positions':(int(first_record),int(last_record))}
        if valid:
            state['bounds']=proposed
            state['revision']+=1
        else:
            st.error('El inicio debe ser anterior o igual al final. Se conserva la vista anterior.')
    bounds=state['bounds']
    if not bounds:
        st.caption('Periodo completo del conjunto disponible.')
    elif dates:
        st.caption(f"Periodo aplicado: {bounds['start']:%d/%m/%Y %H:%M:%S} a {bounds['end']:%d/%m/%Y %H:%M:%S}, extremos incluidos.")
    else:
        st.caption(f"Posiciones aplicadas: {bounds['positions'][0]:,} a {bounds['positions'][1]:,}.")
    return bounds, f"{token}:{state['revision']}"


def describe_plot_view(view, predictions=False):
    if not view['rows']:
        st.info('No hay registros en ese periodo. Cambia las fechas o vuelve al periodo completo.')
    elif view['mode']=='originales':
        noun='puntos de prueba por serie' if predictions else 'registros originales del análisis validado'
        st.caption(f"Detalle: {view['rows']:,} {noun}, sin promediar ni reducir puntos. "
                   "Se mantienen los valores existentes; no se incorporan filas excluidas por validación.")
    else:
        st.warning(f"Este periodo contiene {view['rows']:,} registros. Se muestran {view['points']:,} intervalos resumidos. "
                   f"Reduce el periodo a {INTERACTIVE_POINT_LIMIT:,} registros o menos para ver todas las filas originales.")
        if view['fragmented']:
            st.caption('Hay numerosos tramos separados. El resumen usa marcadores de promedio y barras mínimo–máximo, sin unir intervalos.')
        else:
            st.caption('Línea: promedio del intervalo. Banda: mínimo–máximo. El zoom sobre este panorama no recupera por sí solo registros originales.')
    if view.get('gaps'):
        st.caption(f"Huecos de más de 10 minutos en este periodo: {view['gaps']:,}. Los trazos se interrumpen, sin interpolar.")


def sidebar():
    with st.sidebar:
        st.title(APP_TITLE)
        st.caption('Análisis eléctrico')
        page = st.radio('Navegación', PAGES)
        st.divider(); st.subheader('Archivo de trabajo')
        uploaded = st.file_uploader('Selecciona Excel o CSV', type=['xlsx', 'csv'], key=f'upload_{st.session_state.uploader_key}')
        with st.expander('Opciones de lectura CSV'):
            sep = st.selectbox('Separador', ['Automático', 'Coma', 'Punto y coma', 'Tabulación', 'Barra vertical'])
            encoding = st.selectbox('Codificación', ['utf-8-sig', 'cp1252', 'latin-1'])
            decimal = st.selectbox('Separador decimal', ['.', ','])
            st.caption('Para lecturas_1, lecturas_2 y lecturas_3 conserva los valores iniciales.')
        if st.button('Leer archivo', disabled=uploaded is None, type='primary', width='stretch'):
            try:
                separators = {'Automático': None, 'Coma': ',', 'Punto y coma': ';', 'Tabulación': '\t', 'Barra vertical': '|'}
                with st.spinner('Leyendo archivo en bloques…'):
                    load_upload(uploaded, separators[sep], encoding, decimal)
                st.success('Archivo leído: ' + uploaded.name)
            except Exception as exc:
                st.session_state.load_error = str(exc)
        if st.session_state.load_error:
            st.error('No se reemplazó la carga activa: ' + st.session_state.load_error)
        if st.button('Quitar carga de la sesión', width='stretch'):
            clear_upload(); st.rerun()
        if st.session_state.filename:
            st.caption('Archivo activo: ' + st.session_state.filename)
        st.divider(); st.subheader('Parámetros de análisis')
        fp_limit = st.number_input('Límite de factor de potencia', 0., 1., DEFAULT_FP_LIMIT, .01)
        use_q = st.checkbox('Usar límite de potencia reactiva')
        units = measurement_units(st.session_state.mapping)
        st.caption('Unidad de Q declarada: ' + units.get('potencia_reactiva', 'sin columna asociada'))
        q_limit = st.number_input('Límite de potencia reactiva', min_value=0., value=35., step=1., disabled=not use_q)
        q_mode = st.selectbox('Criterio del límite Q', ['Q mayor que el límite', 'Magnitud |Q| mayor que el límite'], disabled=not use_q)
        omit_zero = st.checkbox('Omitir registros en cero de la alerta de FP', value=False)
        st.caption('Los ceros se conservan en estadísticas. Un registro en cero no confirma que el equipo estuviera apagado.')
        window = st.number_input('Ventana para medias móviles', 2, 60, DEFAULT_ROLLING_WINDOW, 1)
        st.caption('Detector de anomalías: Isolation Forest')
        contamination = st.slider('Proporción esperada de atípicos', .01, .20, DEFAULT_CONTAMINATION, .01)
        st.caption('Los modelos se ejecutan con un botón en Aprendizaje automático.')
    return page, {'fp_limit': fp_limit, 'q_limit': q_limit if use_q else None,
                  'q_absolute': q_mode.startswith('Magnitud'), 'omit_zero': omit_zero,
                  'rolling_window': int(window), 'anomaly_method': 'Detección combinada', 'contamination': contamination}


def column_map():
    return dict(st.session_state.mapping)


def analysis_signature(settings):
    return json.dumps({'archivo_sha256': st.session_state.file_digest, 'mapa': column_map(),
                       'fecha': st.session_state.date_mode, 'decimal': st.session_state.decimal,
                       'parametros': settings}, sort_keys=True, ensure_ascii=False)


def sync_settings(settings):
    signature = analysis_signature(settings)
    if st.session_state.analysis_signature not in (None, signature):
        invalidate()


def analyze(settings):
    if st.session_state.analysis is not None:
        return st.session_state.analysis
    cleaned, report = clean_data(st.session_state.raw, column_map(), st.session_state.date_mode, st.session_state.decimal)
    featured = add_time_features(cleaned, settings['rolling_window'])
    analyzed = apply_electrical_rules(featured, settings['fp_limit'], settings['q_limit'], settings['q_absolute'], settings['omit_zero'])
    analyzed['anomalia_ml'] = pd.Series(pd.NA, index=analyzed.index, dtype='boolean')
    analyzed['ml_evaluado'] = False
    analyzed['anomalia_residual'] = pd.Series(pd.NA, index=analyzed.index, dtype='boolean')
    analyzed['residuo_evaluado'] = False
    analyzed = combine_anomaly_flags(analyzed)
    st.session_state.analysis = (analyzed, report, [])
    st.session_state.analysis_signature = analysis_signature(settings)
    return st.session_state.analysis


def get_analysis(settings):
    if st.session_state.raw is None:
        st.info('Selecciona un archivo en el panel lateral y pulsa Leer archivo.'); return None
    try:
        with st.spinner('Preparando estadísticas y variables temporales…'):
            return analyze(settings)
    except Exception as exc:
        st.error(f'Error durante el procesamiento: {exc}'); return None


def status():
    heading = 'Sin archivo cargado' if st.session_state.raw is None else 'Archivo listo para revisar'
    detail = st.session_state.filename or 'Carga un Excel o CSV para comenzar.'
    st.html(f'<div class="rv-status"><strong>{escape(heading)}</strong><small>{escape(detail)}</small></div>')


def show_home():
    st.header('Inicio'); st.subheader('Análisis de datos eléctricos')
    st.write('Carga datos, confirma sus variables y ejecuta los análisis desde los módulos de la aplicación.')
    status()
    for col, title, body in zip(st.columns(3), ['1 · Cargar', '2 · Revisar', '3 · Analizar'], [
        'Selecciona un Excel o CSV y pulsa Leer archivo.', 'Comprueba columnas, fechas, unidades y calidad.',
        'Consulta estadísticas, gráficas, alertas, modelos y reportes.']):
        with col:
            number, name = title.split(' · ')
            st.html(f'<div class="rv-card"><div class="rv-number">PASO {number}</div><h3>{name}</h3><p>{body}</p></div>')


def show_quality(report):
    cards = st.columns(4)
    for card, label, value in zip(cards, ['Filas originales', 'Utilizables', 'Excluidas del análisis', 'Instantes repetidos'],
        [report['filas_originales'], report['filas_finales'], report['filas_excluidas'], report['fechas_repetidas']]):
        card.metric(label, value)
    st.caption(f"Duplicados completos conservados: {report['duplicados_detectados']}. FP fuera de 0–1: {report['fp_fuera_rango_0_1']}.")
    if report['filas_excluidas']:
        st.warning('El análisis usa el subconjunto que cumple la validación. Los registros señalados siguen en el archivo original y en la vista previa de la sesión.')
    issues = report['incidencias']
    if not issues.empty:
        with st.expander('Registros que requieren revisión'):
            show_table(issues.groupby(['variable', 'motivo', 'excluido_analisis'], dropna=False).size().reset_index(name='Cantidad'))
            preview = issues.head(PREVIEW_ROWS).copy()
            raw = st.session_state.raw
            values = []
            for row in preview.itertuples():
                source = column_map().get(row.variable)
                values.append(str(raw.loc[int(row.registro_origen), source]) if source and int(row.registro_origen) in raw.index else 'Registro completo')
            preview['valor_original'] = values
            preview = preview.rename(columns={'registro_origen': 'Fila de Excel'})
            st.dataframe(preview, hide_index=True, width='stretch')
            st.caption(f'Primeras {len(preview)} incidencias de {len(issues):,}. Una fila puede tener más de un motivo. La fila 1 contiene los encabezados; los datos comienzan en la fila 2.')
    st.caption('No se corrigen unidades ni se sustituyen valores sospechosos. Las advertencias no confirman fallas eléctricas.')


def show_load():
    st.header('Carga de datos'); status()
    raw = st.session_state.raw
    if raw is None:
        return
    a, b, c = st.columns(3)
    a.metric('Filas', len(raw)); b.metric('Columnas', len(raw.columns)); c.metric('Vista previa', min(25, len(raw)))
    st.caption(raw.attrs.get('lectura', ''))
    st.caption(f'Memoria de la tabla de origen: {raw.memory_usage(deep=True).sum()/1024**2:.1f} MiB. El procesamiento requiere memoria adicional.')
    raw_preview = raw.head(25).copy()
    raw_preview.insert(0, 'Fila de Excel', raw_preview.index.to_numpy(dtype='int64'))
    show_table(raw_preview)
    st.subheader('Correspondencia de columnas')
    st.caption('Las variables con * son obligatorias. Las demás son complementarias. Confirma las sugerencias antes de interpretar los resultados.')
    candidates = detect_candidates(raw)
    for key, values in candidates.items():
        if len(values) > 1:
            st.warning(f"{LABELS[key]} tiene varias candidatas: {', '.join(values)}. Selecciona una.")
    with st.form('column_mapping'):
        cols = st.columns(2); selected = {}; options = ['-- No usar --'] + list(raw.columns)
        for i, (key, label) in enumerate(LABELS.items()):
            current = column_map().get(key)
            value = cols[i % 2].selectbox(label, options, index=options.index(current) if current in options else 0)
            selected[key] = None if value == '-- No usar --' else value
        date_mode = st.selectbox('Formato de fecha y hora', DATE_MODES, index=DATE_MODES.index(st.session_state.date_mode))
        decimal = st.selectbox('Decimal en celdas de texto', ['.', ','], index=['.', ','].index(st.session_state.decimal))
        submitted = st.form_submit_button('Confirmar columnas y validar', type='primary')
    if submitted:
        st.session_state.mapping = selected
        st.session_state.date_mode = date_mode; st.session_state.decimal = decimal
        invalidate()
        try:
            with st.spinner('Validando registros…'):
                _, report = clean_data(raw, selected, date_mode, decimal)
            st.session_state.validation = report
        except Exception as exc:
            st.error(str(exc))
    if st.session_state.validation:
        show_quality(st.session_state.validation)
    st.subheader('Unidades declaradas y columnas asociadas')
    units = measurement_units(column_map())
    show_table(pd.DataFrame([{'Variable': LABELS[k], 'Columna original': v, 'Unidad': units.get(k, 'No aplica')}
                            for k, v in column_map().items() if v]))
    st.info('VAR (kVAr) se interpreta como potencia reactiva y VA (kVA) como potencia aparente. Potencia (W) conserva watts. Se respetan las unidades declaradas; no se aplica ningún factor de escala.')
    st.caption('Se conservan ceros, potencia reactiva negativa y registros duplicados. FP fuera de 0–1, valores obligatorios no numéricos y fechas inválidas se separan del análisis con un motivo visible.')


def show_electrical(settings):
    st.header('Análisis eléctrico')
    result = get_analysis(settings)
    if result is None: return
    analyzed, report, _ = result
    st.subheader('Resultado de validación'); show_quality(report)
    st.subheader('Indicadores'); cols = st.columns(4)
    cols[0].metric('FP promedio', f'{analyzed.factor_potencia.mean():.4f}')
    cols[1].metric('Q promedio (' + report['unidades']['potencia_reactiva'] + ')', f'{analyzed.potencia_reactiva.mean():.3f}')
    cols[2].metric('Alertas eléctricas', int(analyzed.alerta_electrica.sum()))
    cols[3].metric('Anomalías Isolation Forest', int(analyzed.anomalia_ml.sum()) if analyzed.ml_evaluado.any() else 'Sin ejecutar')
    st.caption(f'Registros en cero: {int(analyzed.registro_cero.sum()):,}. Permanecen en las estadísticas.')
    st.subheader('Estadísticas descriptivas de las variables')
    show_table(statistics_table(descriptive_statistics(analyzed)), statistics=True)
    st.caption('Promedio y mediana resumen los valores. La desviación estándar describe su variación. Mínimo y máximo muestran extremos. Se usan todas las filas utilizables, no una muestra.')
    st.subheader('Gráficas')
    optional = [c for c in VARIABLE_LABELS if c in analyzed and c not in ['factor_potencia', 'potencia_reactiva', 'potencia_activa', 'potencia_aparente']]
    variable = st.selectbox('Variable complementaria para graficar', optional,
                           format_func=lambda c: variable_label(c, report['unidades'])) if optional else None
    bounds, revision = plot_period_controls(analyzed, 'electricas')
    variables = [c for c in ['factor_potencia', 'potencia_reactiva', 'potencia_activa', 'potencia_aparente', variable] if c]
    view = prepare_interactive_view(analyzed, variables, **bounds)
    describe_plot_view(view)
    if view['rows']:
        draw_interactive(interactive_time_series_chart(view, 'factor_potencia', settings['fp_limit'], revision), 'fp_electrico')
        draw_interactive(interactive_power_profile_chart(view, revision), 'potencias')
        if variable:
            draw_interactive(interactive_time_series_chart(view, variable, revision=revision), 'complementaria')
    st.caption('La correlación y las estadísticas siguen usando todo el conjunto validado. El periodo elegido modifica solamente las gráficas temporales.')
    draw(correlation_chart(analyzed))
    with st.expander('Ver datos procesados'):
        st.dataframe(analyzed.head(PREVIEW_ROWS), hide_index=True, width='stretch')
        st.caption(f'Vista limitada a {PREVIEW_ROWS} filas. Exporta el detalle desde Reportes si lo necesitas.')
    with st.expander('Resumen de calidad'):
        if st.button('Calcular resumen por columna'):
            show_table(data_quality_summary(analyzed))


def _merge_residual_flags(analyzed, model_outputs):
    """Integra las marcas de residuos sin dar por evaluado un modelo ausente."""
    out = analyzed.copy()
    expected_models = ('XGBoost', 'MLP')
    flags_by_model = []
    for model_name in expected_models:
        suffix = model_name.lower().replace(' ', '_')
        if model_name in model_outputs:
            results = model_outputs[model_name]['results']
            for target in TARGETS:
                column = f'anomalia_residual_{target}'
                out[f'{column}_{suffix}'] = results[column].reindex(out.index).astype('boolean')
            flags = results['anomalia_residual'].reindex(out.index).astype('boolean')
        else:
            flags = pd.Series(pd.NA, index=out.index, dtype='boolean')
            for target in TARGETS:
                out[f'anomalia_residual_{target}_{suffix}'] = flags.copy()
        out[f'anomalia_residual_{suffix}'] = flags
        flags_by_model.append(flags)

    positive = pd.Series(False, index=out.index)
    all_models_evaluated = pd.Series(True, index=out.index)
    any_evaluated = pd.Series(False, index=out.index)
    for flags in flags_by_model:
        positive |= flags.fillna(False).astype(bool)
        all_models_evaluated &= flags.notna()
        any_evaluated |= flags.notna()
    residual = pd.Series(pd.NA, index=out.index, dtype='boolean')
    residual.loc[positive] = True
    residual.loc[all_models_evaluated & ~positive] = False
    out['anomalia_residual'] = residual
    out['residuo_evaluado'] = residual.notna()
    return combine_anomaly_flags(out)


def _prediction_anomaly_table(results, target):
    """Devuelve todos los registros de prueba señalados para un objetivo/modelo."""
    flag_col = f'anomalia_residual_{target}'
    if flag_col not in results:
        return pd.DataFrame()
    mask = results[flag_col].fillna(False).astype(bool)
    columns = [
        'registro_origen', 'fecha_hora', f'{target}_real', f'{target}_predicha',
        f'{target}_error_absoluto', f'umbral_error_{target}',
    ]
    table = results.loc[mask, [c for c in columns if c in results]].copy()
    if table.empty:
        return table
    table = table.rename(columns={
        'registro_origen': 'Fila de Excel',
        'fecha_hora': 'Fecha y hora',
        f'{target}_real': 'Valor observado',
        f'{target}_predicha': 'Valor estimado',
        f'{target}_error_absoluto': 'Error absoluto',
        f'umbral_error_{target}': 'Umbral residual',
    })
    return table.sort_values('Error absoluto', ascending=False, kind='stable')


def _combined_anomaly_table(analyzed):
    """Tabla de registros únicos marcados por uno o más métodos."""
    mask = analyzed.get('anomalia_combinada', pd.Series(pd.NA, index=analyzed.index, dtype='boolean')).fillna(False)
    method_columns = [
        'anomalia_residual_factor_potencia_xgboost',
        'anomalia_residual_potencia_reactiva_xgboost',
        'anomalia_residual_factor_potencia_mlp',
        'anomalia_residual_potencia_reactiva_mlp',
        'anomalia_ml',
    ]
    columns = [
        'registro_origen', 'fecha_hora', 'equipo', 'estado', 'factor_potencia',
        'potencia_reactiva', *method_columns, 'puntaje_anomalia',
        'alerta_electrica', 'criterio_incumplido', 'resultado_anomalia_combinada',
    ]
    table = analyzed.loc[mask, [c for c in columns if c in analyzed]].copy()
    if table.empty:
        return table

    labels = {
        'anomalia_residual_factor_potencia_xgboost': 'XGBoost · FP',
        'anomalia_residual_potencia_reactiva_xgboost': 'XGBoost · Q',
        'anomalia_residual_factor_potencia_mlp': 'MLP · FP',
        'anomalia_residual_potencia_reactiva_mlp': 'MLP · Q',
        'anomalia_ml': 'Isolation Forest',
    }
    available = [c for c in labels if c in table]
    flags_bool = pd.DataFrame({
        c: table[c].map(lambda value: False if pd.isna(value) else bool(value)).astype(bool)
        for c in available
    }, index=table.index)
    table['Número de señales'] = flags_bool.sum(axis=1)
    table['Señales específicas'] = flags_bool.apply(
        lambda row: ', '.join(labels[c] for c in available if row[c]), axis=1
    )
    approach_groups = {
        'XGBoost': [c for c in available if c.endswith('_xgboost')],
        'MLP': [c for c in available if c.endswith('_mlp')],
        'Isolation Forest': ['anomalia_ml'] if 'anomalia_ml' in available else [],
    }
    approach_flags = pd.DataFrame({
        name: flags_bool[cols].any(axis=1) if cols else False
        for name, cols in approach_groups.items()
    }, index=table.index)
    table['Enfoques que la señalaron'] = approach_flags.apply(
        lambda row: ', '.join(name for name in approach_groups if row[name]), axis=1
    )
    table['Número de enfoques'] = approach_flags.sum(axis=1)
    table = table.rename(columns={
        'registro_origen': 'Fila de Excel', 'fecha_hora': 'Fecha y hora',
        'equipo': 'Equipo', 'estado': 'Estado', 'factor_potencia': 'FP observado',
        'potencia_reactiva': 'Q observada',
        'anomalia_residual_factor_potencia_xgboost': 'XGBoost · FP',
        'anomalia_residual_potencia_reactiva_xgboost': 'XGBoost · Q',
        'anomalia_residual_factor_potencia_mlp': 'MLP · FP',
        'anomalia_residual_potencia_reactiva_mlp': 'MLP · Q',
        'anomalia_ml': 'Isolation Forest', 'puntaje_anomalia': 'Puntaje IF',
        'alerta_electrica': 'Alerta eléctrica',
        'criterio_incumplido': 'Criterio eléctrico',
    })
    return table.sort_values(['Número de enfoques', 'Número de señales', 'Fila de Excel'], ascending=[False, False, True], kind='stable')


def show_ml(settings):
    st.header('Aprendizaje automático')
    result = get_analysis(settings)
    if result is None:
        return
    analyzed, report, features = result

    st.subheader('Detección de anomalías')
    st.write('**Isolation Forest · detector complementario**')
    st.caption(f'Se ajustará sobre una muestra aleatoria de hasta {ANOMALY_SAMPLE_LIMIT:,} registros válidos. Las filas fuera de la muestra quedan sin evaluar por este método.')
    st.caption('Isolation Forest busca combinaciones estadísticas poco frecuentes entre FP, Q, P, voltaje y corriente, según las columnas disponibles. La proporción esperada de atípicos configura el umbral, no representa una tasa real de fallas.')
    if st.button('Ejecutar Isolation Forest', type='primary'):
        try:
            with st.spinner('Ejecutando Isolation Forest…'):
                analyzed, features = detect_anomalies(analyzed, settings['contamination'])
                analyzed = combine_anomaly_flags(analyzed)
            st.session_state.analysis = (analyzed, report, features)
            st.session_state.pdf = None
            st.session_state.excel = None
        except Exception as exc:
            st.error('No se completó la detección. ' + str(exc))

    if analyzed.ml_evaluado.any():
        ml = analyzed.attrs.get('ml', {})
        a, b, c = st.columns(3)
        a.metric('Registros evaluados por IF', ml.get('registros_evaluados', 0))
        b.metric('Anomalías potenciales IF', ml.get('anomalias', 0))
        c.metric('% marcados por IF', f"{ml.get('porcentaje_anomalias', 0):.2f} %")
        st.caption('Variables utilizadas: ' + ', '.join(variable_label(v, analyzed.attrs.get('units', {})) for v in features))
        table = anomaly_table(analyzed, features, PREVIEW_ROWS, display=True)
        st.subheader('Registros señalados por Isolation Forest')
        if table.empty:
            st.info('Isolation Forest no marcó anomalías con esta configuración.')
        else:
            st.dataframe(table, hide_index=True, width='stretch')
        draw_interactive(anomaly_scatter_chart(analyzed), 'dispersion_isolation_forest')
        st.caption('La dispersión representa FP frente a Q. El detector también puede haber utilizado P, voltaje y corriente. Un puntaje más bajo indica mayor rareza, no gravedad eléctrica.')

    st.divider()
    st.subheader('Predicción de factor de potencia y potencia reactiva')
    st.write('**Modelos incluidos: XGBoost y MLP**')
    st.caption('Cada algoritmo se entrena para estimar dos objetivos: FP y Q. La fecha establece el orden temporal. Se usan P, voltaje, corriente, hora, día de la semana y valores históricos previos de FP/Q cuando estén disponibles.')
    st.caption('No se utiliza el FP ni la Q actuales como predictores de su propia estimación. S es opcional y no es necesaria. Las estimaciones representan una predicción del siguiente registro con lecturas anteriores observadas; no un pronóstico de varios pasos sin nuevas mediciones.')
    if 'fecha_hora' not in analyzed:
        st.warning('Asocia una columna de fecha y hora para entrenar y evaluar los modelos con una separación cronológica.')
        return

    previous = st.session_state.regression_options
    fraction = st.slider('Fracción final reservada para prueba', .15, .40, float(previous[1]), .05)
    limit = st.number_input('Máximo de registros para modelado', 1000, REGRESSION_LIMIT, int(previous[2]), 1000)
    quantile = st.slider('Cuantil para el umbral de error residual', .80, .999, float(previous[3]), .001,
                         help='Se calcula con los errores del tramo de calibración; no con los registros de prueba.')
    options = ('XGBoost y MLP', fraction, int(limit), quantile)
    if options != previous:
        st.session_state.regression = None
        st.session_state.cv = None
        st.session_state.pdf = None
        st.session_state.excel = None
        refreshed = st.session_state.analysis[0].copy()
        residual_columns = [c for c in refreshed.columns if c.startswith('anomalia_residual_')]
        if residual_columns:
            refreshed = refreshed.drop(columns=residual_columns)
        refreshed['anomalia_residual'] = pd.Series(pd.NA, index=refreshed.index, dtype='boolean')
        refreshed['residuo_evaluado'] = False
        refreshed = combine_anomaly_flags(refreshed)
        st.session_state.analysis = (refreshed, report, features)
        analyzed = refreshed
    st.session_state.regression_options = options
    st.caption('La separación tiene tres periodos: entrenamiento para ajustar los modelos, calibración para calcular los umbrales de residuos y prueba final para evaluar predicciones y anomalías. No se mezclan aleatoriamente registros futuros con pasados.')

    if st.button('Entrenar y evaluar XGBoost y MLP', type='primary'):
        st.session_state.regression = None
        st.session_state.cv = None
        st.session_state.pdf = None
        st.session_state.excel = None
        outputs, errors = {}, {}
        with st.spinner('Entrenando los dos modelos para FP y Q…'):
            for model_name in ('XGBoost', 'MLP'):
                try:
                    outputs[model_name] = chronological_prediction(
                        analyzed, model_name, fraction, int(limit), quantile
                    )
                except Exception as exc:
                    errors[model_name] = str(exc)
        if outputs:
            st.session_state.regression = outputs
            analyzed = _merge_residual_flags(analyzed, outputs)
            st.session_state.analysis = (analyzed, report, features)
        for model_name, message in errors.items():
            st.error(f'{model_name}: {message}')
        if outputs:
            st.success(f"Modelos ejecutados correctamente: {', '.join(outputs)}")

    models = st.session_state.regression
    if models:
        analyzed = st.session_state.analysis[0]
        rows = []
        for name, item in models.items():
            for target, metrics in item['metrics'].items():
                rows.append({'Modelo': name, 'Objetivo': TARGETS[target], **metrics})
        metric_frame = pd.DataFrame(rows).rename(columns={'R2': 'R²'}).round(5)
        st.subheader('Métricas de predicción')
        show_table(metric_frame)
        st.caption('MAE y RMSE se expresan en la unidad del objetivo; menor indica menor error. R² mide la variación explicada y puede ser negativo; no es un porcentaje de precisión. FP es adimensional.')

        prediction_source = next(iter(models.values()))['results']
        prediction_bounds, prediction_revision = plot_period_controls(prediction_source, 'predicciones')
        for name, item in models.items():
            st.subheader(name)
            st.caption(f"Entrenamiento: {item['train_rows']:,}; calibración: {item['calibration_rows']:,}; prueba final: {item['test_rows']:,}. Inicio de prueba: {item['partition']['inicio_prueba']}.")
            if any(item['convergence_warning'].values()):
                st.warning('El MLP alcanzó el máximo de iteraciones sin converger en al menos uno de los objetivos. Revisa el resultado y considera ajustar la arquitectura, los datos o las iteraciones.')
            for target, label in TARGETS.items():
                st.write(f'**{label}**')
                flag_col = f'anomalia_residual_{target}'
                error_col = f'{target}_error_absoluto'
                threshold_col = f'umbral_error_{target}'
                try:
                    chart_columns = [
                        f'{target}_real', f'{target}_predicha', flag_col,
                        error_col, threshold_col,
                    ]
                    view = prepare_interactive_view(
                        item['results'], chart_columns,
                        originals_only=True, **prediction_bounds
                    )
                    describe_plot_view(view, predictions=True)
                    if view['rows']:
                        draw_interactive(
                            interactive_prediction_chart(
                                view, name, analyzed.attrs.get('units'),
                                prediction_revision, target=target,
                                anomaly_flag=flag_col, error_column=error_col,
                                threshold_column=threshold_col,
                            ),
                            f'prediccion_{name}_{target}'
                        )
                except ValueError as exc:
                    st.warning(str(exc))

                flagged_table = _prediction_anomaly_table(item['results'], target)
                flagged_count = len(flagged_table)
                evaluated_count = len(item['results'])
                percentage = 100 * flagged_count / evaluated_count if evaluated_count else 0.0
                threshold_info = item['residual_thresholds'][target]
                metric_cols = st.columns(4)
                metric_cols[0].metric('Anomalías potenciales', f'{flagged_count:,}')
                metric_cols[1].metric('Registros evaluados', f'{evaluated_count:,}')
                metric_cols[2].metric('Porcentaje señalado', f'{percentage:.2f} %')
                metric_cols[3].metric('Umbral residual', f"{threshold_info['umbral_error_absoluto']:.6g}")
                st.caption(
                    f"Cuantil {threshold_info['cuantil']:.3f}; umbral calculado con "
                    f"{threshold_info['filas_calibracion']:,} registros de calibración. "
                    'El marcador rojo indica una observación cuyo error absoluto superó ese umbral.'
                )
                st.write(f'**Registros señalados — {name} · {label}**')
                if flagged_table.empty:
                    st.success('No se identificaron anomalías residuales para este objetivo con el umbral seleccionado.')
                else:
                    st.dataframe(flagged_table.head(PREVIEW_ROWS), hide_index=True, width='stretch')
                    if flagged_count > PREVIEW_ROWS:
                        st.caption(f'Se muestran {PREVIEW_ROWS:,} de {flagged_count:,} registros. Descarga el CSV para consultar todos.')
                    st.download_button(
                        'Descargar todos los registros señalados (CSV)',
                        data=flagged_table.to_csv(index=False).encode('utf-8-sig'),
                        file_name=f'anomalias_{name.lower()}_{target}.csv',
                        mime='text/csv',
                        key=f'download_anomalias_{name}_{target}',
                    )

                prediction_metrics = item['metrics'][target]
                unit = analyzed.attrs.get('units', {}).get(target, '')
                if target == 'factor_potencia':
                    unit = 'adimensional'
                value_cols = st.columns(3)
                value_cols[0].metric('MAE', f"{prediction_metrics['MAE']:.6g}")
                value_cols[1].metric('RMSE', f"{prediction_metrics['RMSE']:.6g}")
                r2_value = prediction_metrics['R2']
                value_cols[2].metric('R²', f'{r2_value:.5f}' if pd.notna(r2_value) else 'N/D')
                st.caption(
                    f"Métricas de prueba para {label}. MAE y RMSE se expresan en {unit or 'la unidad declarada de la variable'}; "
                    'menores valores indican menor error. R² no representa un porcentaje de precisión.'
                )
            with st.expander('Detalles de ' + name):
                st.write('Umbrales de error calculados en calibración:')
                show_table(pd.DataFrame([
                    {'Objetivo': TARGETS[target], 'Umbral de error absoluto': info['umbral_error_absoluto'],
                     'Cuantil': info['cuantil'], 'Filas de calibración': info['filas_calibracion']}
                    for target, info in item['residual_thresholds'].items()
                ]).round(5))
                st.write('Importancia / resumen de predictores para Q:')
                show_table(item['importance'])
                st.write('Resumen de pesos de primera capa para FP (MLP) o importancia para FP (XGBoost):')
                show_table(item['importance_factor_potencia'])
                results_preview = item['results'].head(PREVIEW_ROWS).rename(columns={'registro_origen': 'Fila de Excel'})
                st.dataframe(results_preview, hide_index=True, width='stretch')

        if st.button('Ejecutar validación temporal interna (3 divisiones)'):
            try:
                with st.spinner('Validando dentro del periodo previo a la prueba final…'):
                    cv_frames = [time_series_cv(analyzed, name, 3, fraction, int(limit)) for name in models]
                    st.session_state.cv = pd.concat(cv_frames, ignore_index=True)
                st.session_state.pdf = None
                st.session_state.excel = None
            except Exception as exc:
                st.error('No se completó la validación temporal. ' + str(exc))
        if st.session_state.cv is not None:
            st.subheader('Validación temporal interna')
            show_table(st.session_state.cv.round(5))

    st.divider()
    st.subheader('Resultado de detección combinada')
    analyzed = st.session_state.analysis[0]
    residual_count = int(analyzed.get('anomalia_residual', pd.Series(False, index=analyzed.index)).fillna(False).sum())
    iforest_count = int(analyzed.get('anomalia_ml', pd.Series(False, index=analyzed.index)).fillna(False).sum())
    combined_count = int(analyzed.get('anomalia_combinada', pd.Series(False, index=analyzed.index)).fillna(False).sum())
    a, b, c = st.columns(3)
    a.metric('Marcadas por residuos', residual_count if analyzed.get('residuo_evaluado', pd.Series(False, index=analyzed.index)).any() else 'Pendiente')
    b.metric('Marcadas por Isolation Forest', iforest_count if analyzed.ml_evaluado.any() else 'Pendiente')
    c.metric('Marcadas por ambos enfoques', combined_count if (analyzed.ml_evaluado.any() or analyzed.get('residuo_evaluado', pd.Series(False, index=analyzed.index)).any()) else 'Pendiente')
    st.caption('La combinación marca una fila si cualquiera de los dos enfoques la identifica. Solo la clasifica como no marcada cuando ambos enfoques ya la evaluaron y ninguno la señala. Una evaluación parcial se conserva como pendiente.')
    combined_table = _combined_anomaly_table(analyzed)
    if combined_table.empty:
        st.info('Todavía no hay registros marcados por la detección combinada. Ejecuta ambos enfoques para obtener una comparación completa.')
    else:
        unique_count = int(combined_table['Fila de Excel'].nunique())
        multiple_count = int(combined_table['Número de enfoques'].ge(2).sum())
        single_count = unique_count - multiple_count
        summary_cols = st.columns(3)
        summary_cols[0].metric('Registros únicos señalados', f'{unique_count:,}')
        summary_cols[1].metric('Señalados por varios enfoques', f'{multiple_count:,}')
        summary_cols[2].metric('Señalados por un enfoque', f'{single_count:,}')
        st.dataframe(combined_table.head(PREVIEW_ROWS), hide_index=True, width='stretch')
        st.caption(
            f'Se muestran hasta {PREVIEW_ROWS:,} registros únicos. Un mismo registro puede aparecer en varios métodos, '
            'pero aquí se cuenta una sola vez. Las señales no constituyen un diagnóstico confirmado de falla.'
        )
        if unique_count > PREVIEW_ROWS:
            st.download_button(
                'Descargar resumen general completo (CSV)',
                data=combined_table.to_csv(index=False).encode('utf-8-sig'),
                file_name='resumen_general_anomalias.csv', mime='text/csv',
                key='download_resumen_general_anomalias',
            )
    st.info('Una alerta eléctrica indica el incumplimiento de un límite configurado. Un residuo elevado indica que la medición se alejó de la estimación. Isolation Forest identifica combinaciones estadísticas atípicas. Ninguna señal confirma por sí sola una falla eléctrica.')


def report_context(analyzed, report, settings):
    models = st.session_state.regression
    ml = analyzed.attrs.get('ml', {})
    residual_evaluated = analyzed.get('residuo_evaluado', pd.Series(False, index=analyzed.index)).astype(bool)
    residual_flags = analyzed.get('anomalia_residual', pd.Series(pd.NA, index=analyzed.index, dtype='boolean'))
    combined_flags = analyzed.get('anomalia_combinada', pd.Series(pd.NA, index=analyzed.index, dtype='boolean'))
    summary = {
        'Registros utilizables': len(analyzed),
        'Registros excluidos': report['filas_excluidas'],
        'FP promedio': round(analyzed.factor_potencia.mean(), 4),
        'Q promedio': round(analyzed.potencia_reactiva.mean(), 4),
        'Alertas eléctricas': int(analyzed.alerta_electrica.sum()),
        'Anomalías por residuos': int(residual_flags.fillna(False).sum()) if residual_evaluated.any() else 'Sin ejecutar',
        'Anomalías Isolation Forest': int(analyzed.anomalia_ml.fillna(False).sum()) if ml else 'Sin ejecutar',
        'Anomalías combinadas': int(combined_flags.fillna(False).sum()) if (ml or residual_evaluated.any()) else 'Sin ejecutar',
        'Registros evaluados por Isolation Forest': ml.get('registros_evaluados', 0),
        '% marcados por Isolation Forest': ml.get('porcentaje_anomalias', 'Sin ejecutar'),
        'Método de detección': 'Residuos de predicción + Isolation Forest',
    }
    model_metadata = {}
    for name, item in (models or {}).items():
        model_metadata[name] = {
            'metricas': item['metrics'], 'particion': item['partition'],
            'variables': item['features'], 'umbrales_residuales': item['residual_thresholds'],
            'cuantil_residual': item['residual_quantile'],
            'filas_entrenamiento': item['train_rows'],
            'filas_calibracion': item['calibration_rows'],
            'filas_prueba': item['test_rows'],
            'advertencia_convergencia': item['convergence_warning'],
        }
    metadata = {
        'archivo': st.session_state.filename, 'sha256': st.session_state.file_digest,
        'columnas': [f'{LABELS.get(k,k)}: {v}' for k,v in column_map().items() if v],
        'unidades': report['unidades'], 'limite_fp': settings['fp_limit'],
        'limpieza': {k:v for k,v in report.items() if k != 'incidencias'},
        'filtros': ['FP 0 a 1 y valores obligatorios finitos; fechas válidas cuando se seleccionan.',
                    'Ceros, Q negativa y duplicados conservados. No se modifica el archivo original.'],
        'parametros': [f'{k}: {v}' for k,v in settings.items()] + [
            f'Formato fecha: {st.session_state.date_mode}',
            'Unidades: ' + json.dumps(report['unidades'], ensure_ascii=False)],
        'ml': ml, 'deteccion_combinada': {
            'metodos': ['Residuos de XGBoost', 'Residuos de MLP', 'Isolation Forest'],
            'regla': 'Se marca si cualquiera de los enfoques identifica una anomalía; una fila solo queda como no marcada cuando ambos métodos principales de detección han sido evaluados.',
            'registros_con_residuo': int(residual_evaluated.sum()),
            'anomalias_residuales': int(residual_flags.fillna(False).sum()) if residual_evaluated.any() else 0,
            'anomalias_combinadas': int(combined_flags.fillna(False).sum()) if (ml or residual_evaluated.any()) else 0,
        },
        'reglas_electricas': analyzed.attrs.get('reglas_electricas', {}),
        'cv': st.session_state.cv.to_dict('records') if st.session_state.cv is not None else [],
        'modelos': model_metadata,
    }
    return summary, metadata


def show_reports(settings):
    st.header('Reportes')
    result = get_analysis(settings)
    if result is None: return
    analyzed, report, _ = result
    stats = descriptive_statistics(analyzed)
    summary, metadata = report_context(analyzed, report, settings)
    models = st.session_state.regression
    st.write('**Archivo analizado:**', st.session_state.filename)
    show_table(pd.DataFrame([summary]))
    st.caption('El PDF y el Excel incluyen solo modelos efectivamente ejecutados con el archivo y los parámetros actuales.')
    if st.button('Preparar reporte PDF', type='primary'):
        try:
            with st.spinner('Preparando PDF…'):
                st.session_state.pdf = build_pdf(stats, summary, models=models, metadata=metadata, analyzed=analyzed)
        except Exception as exc:
            st.error(f'No se pudo generar PDF: {exc}')
    if st.session_state.pdf:
        st.download_button('Descargar reporte PDF', st.session_state.pdf, 'reporte_analisis_electrico.pdf', 'application/pdf')
    mode = st.radio('Contenido del Excel', ['Resumen y modelos', 'Detalle completo y modelos'])
    st.caption('Resumen: estadísticas, parámetros, incidencias y resultados ML ejecutados. Detalle: añade todos los registros utilizables y alertas; con un millón de filas puede tardar varios minutos. Las hojas se dividen automáticamente.')
    if st.button('Preparar resultados Excel'):
        st.session_state.excel = None
        try:
            with st.spinner('Generando Excel…'):
                detail = mode == 'Detalle completo y modelos'
                comparison = (pd.DataFrame([{'Modelo': n, 'Objetivo': TARGETS[target], **metrics}
                    for n, item in models.items() for target, metrics in item['metrics'].items()]) if models else None)
                evaluated = analyzed.ml_evaluado | analyzed.get('residuo_evaluado', pd.Series(False, index=analyzed.index))
                flagged = analyzed.anomalia_combinada.fillna(False) | analyzed.alerta_electrica
                selected = analyzed.loc[flagged] if detail else analyzed.loc[evaluated]
                st.session_state.excel = (mode, results_to_excel(analyzed if detail else analyzed.head(0), stats, selected,
                    cv_results=st.session_state.cv, comparison_df=comparison, model_results=models,
                    quality=report['incidencias'], metadata={**metadata, 'modo_excel': mode, 'resumen': summary}))
        except Exception as exc:
            st.error(f'No se pudo generar Excel: {exc}')
    if st.session_state.excel and st.session_state.excel[0] == mode:
        st.success('Excel preparado. Pulsa Descargar resultados Excel para guardarlo.')
        st.download_button('Descargar resultados Excel', st.session_state.excel[1], 'resultados_analisis_electrico.xlsx', 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
    if st.button('Guardar este análisis en el historial', type='primary'):
        try:
            save_history(DB_PATH, st.session_state.filename, len(analyzed), float(analyzed.factor_potencia.mean()),
                         float(analyzed.potencia_reactiva.mean()), int(analyzed.alerta_electrica.sum()),
                         int(analyzed.anomalia_combinada.fillna(False).sum()) if (analyzed.ml_evaluado.any() or analyzed.get('residuo_evaluado', pd.Series(False, index=analyzed.index)).any()) else None,
                         'Residuos de predicción + Isolation Forest', metadata)
            st.success('Análisis guardado en el historial local. Solo metadatos, parámetros y resúmenes.')
        except Exception as exc:
            st.error(f'No se pudo guardar el historial: {exc}')


def show_history():
    st.header('Historial')
    history = read_history(DB_PATH)
    if history.empty: st.info('Todavía no hay análisis guardados.')
    else: st.dataframe(history, hide_index=True, width='stretch')


def main():
    st.set_page_config(page_title=APP_TITLE, layout='wide')
    init_state()
    page, settings = sidebar()
    sync_settings(settings)
    apply_appearance()
    st.title(APP_TITLE)
    st.html('<div class="rv-hero"><div class="rv-kicker">Análisis eléctrico</div><div class="rv-description">Aplicación para evaluar el comportamiento del factor de potencia y potencia reactiva de cargas eléctricas inductivas.</div></div>')
    if page == 'Inicio': show_home()
    elif page == 'Carga de datos': show_load()
    elif page == 'Análisis eléctrico': show_electrical(settings)
    elif page == 'Aprendizaje automático': show_ml(settings)
    elif page == 'Reportes': show_reports(settings)
    else: show_history()
    st.divider()
    st.caption('Uso local. Los archivos cargados permanecen solo en la sesión; el historial se almacena localmente al guardarlo de forma explícita.')


if __name__ == '__main__':
    main()
