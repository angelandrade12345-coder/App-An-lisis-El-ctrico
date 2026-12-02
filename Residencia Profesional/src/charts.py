"""Gráficas"""
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
from .presentation import VARIABLE_LABELS, variable_label
from .config import MAX_GRAPH_POINTS


def _figure(figsize=(9, 4.5)):
    with plt.style.context('dark_background'):
        fig, ax = plt.subplots(figsize=figsize)
    _style(fig, ax)
    return fig, ax


def _style(fig, ax):
    fig.patch.set_facecolor('#1E293B')
    ax.set_facecolor('#0E1117')
    ax.tick_params(colors='#CBD5E1')
    ax.grid(True, linestyle=':', alpha=.3)
    for spine in ax.spines.values():
        spine.set_color('#53697a')


def _finish(fig, ax, dates=False):
    ax.title.set_color('#F8FAFC'); ax.xaxis.label.set_color('#CBD5E1'); ax.yaxis.label.set_color('#CBD5E1')
    if dates:
        locator = mdates.AutoDateLocator(minticks=3, maxticks=6)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    if ax.get_legend_handles_labels()[0]:
        ax.legend(facecolor='#0E1117', labelcolor='#F8FAFC', edgecolor='#53697a', fontsize=8)
    fig.tight_layout()
    return fig


def plot_summary(df: pd.DataFrame, variable: str, max_points: int = MAX_GRAPH_POINTS) -> pd.DataFrame:
    """Conserva mínimo/máximo por intervalo; no altera df ni los datos de los modelos."""
    if 'fecha_hora' in df:
        series = pd.Series(df[variable].to_numpy(), index=pd.DatetimeIndex(df.fecha_hora)).sort_index(kind='stable')
        if len(series) > max_points:
            span = (series.index.max() - series.index.min()).total_seconds()
            seconds = max(1, int(np.ceil((span + 1) / max_points)))
            return series.resample(f'{seconds}s', origin=series.index.min()).agg(['mean', 'min', 'max', 'count'])
        
        result = pd.DataFrame({'mean': series, 'min': series, 'max': series, 'count': 1})
        gaps = series.index.to_series().diff() > pd.Timedelta(minutes=10)
        extra = series.index[gaps.to_numpy()] - pd.Timedelta(seconds=1)
        if len(extra):
            result = pd.concat([result, pd.DataFrame(index=extra, columns=result.columns)]).sort_index(kind='stable')
        return result
    series = df[variable]
    if len(series) > max_points:
        group = np.arange(len(series)) // int(np.ceil(len(series) / max_points))
        summary = series.groupby(group).agg(['mean', 'min', 'max', 'count'])
        summary.index = summary.index * int(np.ceil(len(series) / max_points)) + 1
        return summary
    return pd.DataFrame({'mean': series.to_numpy(), 'min': series.to_numpy(), 'max': series.to_numpy(), 'count': 1}, index=np.arange(1, len(df)+1))


def _draw(ax, df, variable, color, label):
    summary = plot_summary(df, variable)
    aggregated = len(df) > MAX_GRAPH_POINTS
    ax.plot(summary.index, summary['mean'].to_numpy(dtype=float), color=color, linewidth=1.2,
            label=label + (' · promedio por intervalo' if aggregated else ''))
    if aggregated:
        ax.fill_between(summary.index, summary['min'].to_numpy(dtype=float), summary['max'].to_numpy(dtype=float),
                        color=color, alpha=.23, label='Mínimo–máximo por intervalo')
    return summary


def time_series_chart(df: pd.DataFrame, variable: str, fp_limit: float | None = None):
    fig, ax = _figure()
    label = variable_label(variable, df.attrs.get('units'))
    _draw(ax, df, variable, '#38BDF8', label)
    if 'anomalia_ml' in df:
        flagged = df.loc[df.anomalia_ml.fillna(False)]
        if len(flagged) > 500:
            flagged = flagged.iloc[np.linspace(0, len(flagged)-1, 500, dtype=int)]
        x = flagged.fecha_hora if 'fecha_hora' in flagged else flagged.index + 1
        if len(flagged):
            ax.scatter(x, flagged[variable], color='#FB923C', marker='x', s=20, label='Anomalías ML (hasta 500)', zorder=4)
    if variable == 'factor_potencia' and fp_limit is not None:
        ax.axhline(fp_limit, color='#F87171', linestyle='--', label=f'Límite FP {fp_limit:.2f}')
    ax.set_title(f'Evolución de {VARIABLE_LABELS.get(variable, variable)}')
    ax.set_xlabel('Fecha y hora' if 'fecha_hora' in df else 'Registro ordenado')
    ax.set_ylabel(label)
    return _finish(fig, ax, 'fecha_hora' in df)


def power_profile_chart(df: pd.DataFrame):
    variables = [c for c in ['potencia_reactiva', 'potencia_activa', 'potencia_aparente'] if c in df]
    with plt.style.context('dark_background'):
        fig, axes = plt.subplots(len(variables), 1, figsize=(10, max(3, len(variables)*2.3)), squeeze=False)
    for ax, var, color in zip(axes[:, 0], variables, ['#FBBF24', '#34D399', '#A78BFA']):
        _style(fig, ax)
        label = variable_label(var, df.attrs.get('units'))
        _draw(ax, df, var, color, label)
        ax.set_title(label, fontsize=10)
        ax.set_ylabel(df.attrs.get('units', {}).get(var, 'Unidad no declarada'))
        _finish(fig, ax, 'fecha_hora' in df)
    axes[-1, 0].set_xlabel('Fecha y hora' if 'fecha_hora' in df else 'Registro ordenado', color='#CBD5E1')
    fig.tight_layout()
    return fig


def real_vs_predicted_chart(results: pd.DataFrame, model_name: str = 'Modelo', analyzed=None,
                            target: str = 'potencia_reactiva'):
    real_col, predicted_col = f'{target}_real', f'{target}_predicha'
    data = results[[real_col, predicted_col]].copy()
    if 'fecha_hora' in results:
        data['fecha_hora'] = results.fecha_hora
    elif analyzed is not None and 'fecha_hora' in analyzed:
        data['fecha_hora'] = analyzed.loc[results.index, 'fecha_hora']
    fig, ax = _figure((10, 4.5))
    _draw(ax, data, real_col, '#F8FAFC', 'Valor real')
    _draw(ax, data, predicted_col, '#A78BFA', 'Predicción')
    ax.set_title('Real frente a predicho · ' + model_name + ' · ' + VARIABLE_LABELS.get(target, target))
    ax.set_xlabel('Fecha y hora de prueba' if 'fecha_hora' in data else 'Registro de prueba')
    ax.set_ylabel(variable_label(target, analyzed.attrs.get('units') if analyzed is not None else {}))
    return _finish(fig, ax, 'fecha_hora' in data)


def correlation_chart(df: pd.DataFrame, columns=None):
    cols = columns or [c for c in ['factor_potencia', 'potencia_reactiva', 'potencia_activa', 'potencia_aparente', 'voltaje', 'corriente'] if c in df]
    cols = [c for c in cols if c in df and pd.api.types.is_numeric_dtype(df[c])]
    fig, ax = _figure((max(7, len(cols)*.9), max(5.5, len(cols)*.7)))
    ax.grid(False)
    if len(cols) < 2:
        ax.text(.5, .5, 'Selecciona al menos dos variables numéricas.', ha='center', color='white')
        return fig
    corr = df[cols].corr()
    image = ax.imshow(np.ma.masked_invalid(corr.to_numpy()), vmin=-1, vmax=1, cmap='viridis')
    labels = [VARIABLE_LABELS.get(c, c) for c in cols]
    ax.set_xticks(range(len(cols)), labels, rotation=35, ha='right')
    ax.set_yticks(range(len(cols)), labels)
    for i in range(len(cols)):
        for j in range(len(cols)):
            val = corr.iloc[i, j]
            ax.text(j, i, 'N/D' if pd.isna(val) else f'{val:.2f}', ha='center', va='center', fontsize=8, color='black' if val > .4 else 'white')
    ax.set_title('Correlación · N/D = variable constante o datos insuficientes')
    fig.colorbar(image, ax=ax, fraction=.046, pad=.04).ax.tick_params(colors='#F8FAFC')
    return _finish(fig, ax)

import plotly.graph_objects as go
from plotly.subplots import make_subplots

INTERACTIVE_POINT_LIMIT = 20_000
OVERVIEW_BINS = 1200
LONG_GAP = pd.Timedelta(minutes=10)
PLOTLY_CONFIG = {
    'scrollZoom': True, 'displaylogo': False, 'displayModeBar': True,
    'doubleClick': 'reset', 'responsive': True,
    'modeBarButtonsToRemove': ['select2d', 'lasso2d'],
    'toImageButtonOptions': {'format': 'png', 'filename': 'grafica_electrica'},
}


def prepare_interactive_view(df, variables, start=None, end=None, positions=None,
                             originals_only=False):
    """Filtra siempre desde df, nunca desde un resumen previo.

    Devuelve exclusivamente las columnas y puntos necesarios para representar la vista.
    No altera df, las reglas, los resultados ML ni sus métricas.
    """
    variables = [v for v in variables if v in df]
    dates = 'fecha_hora' in df
    extra = [c for c in ['fecha_hora', 'registro_origen', 'anomalia_ml'] if c in df]
    columns = list(dict.fromkeys(variables + extra))
    if dates:
        if start is not None and end is not None and pd.Timestamp(start) > pd.Timestamp(end):
            raise ValueError('El inicio debe ser anterior o igual al final.')
        mask = df.fecha_hora.notna()
        if start is not None:
            mask &= df.fecha_hora.ge(pd.Timestamp(start))
        if end is not None:
            mask &= df.fecha_hora.le(pd.Timestamp(end))
        frame = df.loc[mask, columns]
        if not frame.fecha_hora.is_monotonic_increasing:
            frame = frame.sort_values('fecha_hora', kind='stable')
        position_start = 0
    else:
        lo, hi = positions if positions is not None else (1, len(df))
        if lo < 1 or hi < lo or hi > len(df):
            raise ValueError('Intervalo de registros fuera del conjunto disponible.')
        position_start = lo - 1
        frame = df.iloc[lo-1:hi][columns]
    count = len(frame)
    view = {'rows': count, 'dates': dates, 'units': dict(df.attrs.get('units', {})),
            'mode': 'originales' if count <= INTERACTIVE_POINT_LIMIT else 'resumen',
            'series': {}, 'fragmented': False, 'anomalies': None,
            'row_first': None, 'row_last': None}
    if frame.empty:
        view.update(x=[], segments=np.array([], dtype=int), ids=[], range=None, points=0, gaps=0)
        return view
    if originals_only and count > INTERACTIVE_POINT_LIMIT:
        raise ValueError(f'El periodo contiene {count:,} puntos de prueba. Reduce el periodo a '
                         f'{INTERACTIVE_POINT_LIMIT:,} o menos para mostrarlos todos sin resumir.')
    if dates:
        t = frame.fecha_hora.astype('int64').to_numpy()
        segments = np.r_[0, np.cumsum(np.diff(t) > LONG_GAP.value)]
        first, last = frame.fecha_hora.iloc[0], frame.fecha_hora.iloc[-1]
        view['range'] = [str(pd.Timestamp(start) if start is not None else first),
                         str(pd.Timestamp(end) if end is not None else last)]
        if view['range'][0] == view['range'][1]:
            view['range'] = [str(first-pd.Timedelta(seconds=1)), str(last+pd.Timedelta(seconds=1))]
        view['gaps'] = int(segments[-1])
    else:
        t = np.arange(position_start+1, position_start+count+1)
        segments = np.zeros(count, dtype=int)
        view['range'] = [int(t[0])-.5, int(t[-1])+.5]
        view['gaps'] = 0
    if count <= INTERACTIVE_POINT_LIMIT:
        view['x'] = frame.fecha_hora.dt.strftime('%Y-%m-%dT%H:%M:%S.%f').tolist() if dates else t.tolist()
        view['segments'] = segments
        view['ids'] = frame.registro_origen.tolist() if 'registro_origen' in frame else (np.arange(count)+position_start+1).tolist()
        for var in variables:
            view['series'][var] = {'y': frame[var].to_numpy(dtype=float)}
    else:
        
        width = max(1, (int(t[-1])-int(t[0])+OVERVIEW_BINS) // OVERVIEW_BINS)
        table = frame[variables].copy()
        if 'registro_origen' in frame:
            table['_source_row'] = frame['registro_origen'].to_numpy(dtype=np.int64)
        else:
            table['_source_row'] = np.arange(position_start + 2, position_start + count + 2, dtype=np.int64)
        table['_bucket'] = (t-t[0]) // width
        table['_segment'] = segments
        table['_time'] = t
        grouped = table.groupby(['_segment', '_bucket'], sort=True)
        if grouped.ngroups > OVERVIEW_BINS*2:
            
            view['fragmented'] = True
            grouped = table.groupby('_bucket', sort=True)
        agg = {v: ['mean', 'min', 'max', 'count'] for v in variables}
        agg.update({'_time': ['min', 'max'], '_segment': ['first'],
                    '_source_row': ['min', 'max']})
        summary = grouped.agg(agg)
        starts = summary[('_time', 'min')]
        view['x'] = pd.to_datetime(starts).dt.strftime('%Y-%m-%dT%H:%M:%S.%f').tolist() if dates else starts.tolist()
        segment_ids = summary[('_segment', 'first')].to_numpy()
        bucket_ids = (summary.index.to_numpy() if view['fragmented'] else
                      summary.index.get_level_values('_bucket').to_numpy())
     
        view['segments'] = np.r_[0, np.cumsum((np.diff(segment_ids) != 0) | (np.diff(bucket_ids) > 1))]
        view['row_first'] = summary[('_source_row', 'min')].to_numpy(dtype=np.int64)
        view['row_last'] = summary[('_source_row', 'max')].to_numpy(dtype=np.int64)
        view['ids'] = None
        for var in variables:
            view['series'][var] = {k: summary[(var, field)].to_numpy(dtype=float)
                                   for k, field in [('y','mean'), ('min','min'), ('max','max'), ('count','count')]}
    view['points'] = len(view['x'])
    if 'anomalia_ml' in frame:
        flagged = frame.loc[frame.anomalia_ml.fillna(False)]
        total = len(flagged)
        if view['mode'] == 'resumen' and total > 500:
            flagged = flagged.iloc[np.linspace(0, total-1, 500, dtype=int)]
        if not flagged.empty:
            if dates:
                xflag = flagged.fecha_hora.dt.strftime('%Y-%m-%dT%H:%M:%S.%f').tolist()
            else:
                xflag = (np.flatnonzero(frame.anomalia_ml.fillna(False).to_numpy()) + position_start+1)
                if view['mode'] == 'resumen' and total > 500:
                    xflag = xflag[np.linspace(0, total-1, 500, dtype=int)]
                xflag = xflag.tolist()
            view['anomalies'] = {'x': xflag, 'total': total,
                                 'ids': flagged.registro_origen.tolist() if 'registro_origen' in flagged else ['']*len(flagged),
                                 'series': {v: flagged[v].to_numpy(dtype=float).tolist() for v in variables}}
    return view


def _safe_number(value):
    return None if pd.isna(value) or not np.isfinite(value) else float(value)


def _trace_arrays(view, variable):
    xs, ys, custom = [], [], []
    series = view['series'][variable]
    segments = view['segments']
    for i, x in enumerate(view['x']):
        if i and segments[i] != segments[i-1]:
            xs.append(None); ys.append(None); custom.append(None)
        xs.append(x); ys.append(_safe_number(series['y'][i]))
        if view['ids'] is not None:
            custom.append(int(view['ids'][i]))
        else:
            custom.append([int(series['count'][i]), int(view['row_first'][i]), int(view['row_last'][i])])
    return xs, ys, custom


def _band_arrays(view, variable):
    series = view['series'][variable]
    xs, ys, run = [], [], []
    def flush():
        if not run:
            return
        indices = run + run[::-1] + [run[0]]
        xs.extend([view['x'][i] for i in indices] + [None])
        ys.extend([float(series['min'][i]) for i in run] +
                  [float(series['max'][i]) for i in run[::-1]] +
                  [float(series['min'][run[0]])] + [None])
        run.clear()
    for i in range(view['points']):
        valid = np.isfinite(series['min'][i]) and np.isfinite(series['max'][i])
        if not valid or (i and view['segments'][i] != view['segments'][i-1]):
            flush()
        if valid:
            run.append(i)
    flush()
    return xs, ys


def _add_plotly_series(fig, view, variable, color, name, row=None, dash=None):
    placement = {'row': row, 'col': 1} if row else {}
    series = view['series'][variable]
    summary = view['mode'] == 'resumen'
    if summary and not view['fragmented']:
        bx, by = _band_arrays(view, variable)
        rgb = ','.join(str(int(color[i:i+2],16)) for i in (1,3,5))
        fig.add_trace(go.Scatter(x=bx, y=by, mode='lines', line={'width':0},
            fill='toself', fillcolor=f'rgba({rgb},0.2)', hoverinfo='skip',
            name=name+' · mínimo–máximo', legendgroup=variable, connectgaps=False), **placement)
    xs, ys, custom = _trace_arrays(view, variable)
    xformat = '%{x|%d/%m/%Y %H:%M:%S}' if view['dates'] else 'Posición: %{x}'
    detail = ('Extremos de filas de Excel representadas: %{customdata[1]}–%{customdata[2]}'
              '<br>Registros válidos incluidos: %{customdata[0]}' if summary
              else 'Fila de Excel: %{customdata}')
    title = name + (' · promedio por intervalo' if summary else '')
    cls = go.Scatter if summary else go.Scattergl
    kwargs = {}
    if view['fragmented']:
        xs, ys = view['x'], [_safe_number(v) for v in series['y']]
        custom = [[int(series['count'][i]), int(view['row_first'][i]), int(view['row_last'][i])]
                  for i in range(view['points'])]
        kwargs['error_y'] = dict(type='data', symmetric=False,
            array=(series['max']-series['y']).tolist(), arrayminus=(series['y']-series['min']).tolist(),
            thickness=1, width=0)
    fig.add_trace(cls(x=xs, y=ys, customdata=custom, name=title, legendgroup=variable,
        mode='markers' if view['fragmented'] else ('lines' if summary else 'lines+markers'),
        line=dict(color=color, width=1.3, dash=dash or 'solid'), marker=dict(color=color, size=3),
        connectgaps=False, hovertemplate=xformat+'<br>'+name+': %{y:.6g}<br>'+detail+'<extra></extra>',
        **kwargs), **placement)
    
def _plotly_layout(fig, view, title, revision, panels=1, slider=True):
    reset = {}
    for i in range(1, panels+1):
        axis = '' if i == 1 else str(i)
        reset.update({f'xaxis{axis}.range':view['range'], f'xaxis{axis}.autorange':False,
                      f'yaxis{axis}.autorange':True})
    fig.update_layout(template='plotly_dark', paper_bgcolor='#17232e', plot_bgcolor='#101820',
        font=dict(color='#eef4f7', size=12), title=dict(text=title, x=.01, y=.98),
        height=540 if panels==1 else 250*panels+250,
        margin=dict(l=65,r=30,t=115,b=140), hovermode='closest', dragmode='zoom',
        uirevision=str(revision), legend=dict(orientation='h', yref='container', y=.01, yanchor='bottom', x=0),
        updatemenus=[dict(type='buttons', direction='right', x=0, xanchor='left', y=1, yanchor='bottom', pad=dict(b=35), showactive=False,
            bgcolor='#21313e', bordercolor='#53697a', font=dict(color='#eef4f7'),
            buttons=[dict(label='Zoom',method='relayout',args=[{'dragmode':'zoom'}]),
                     dict(label='Desplazar',method='relayout',args=[{'dragmode':'pan'}]),
                     dict(label='Restablecer vista',method='relayout',args=[reset])])],
        meta=dict(mode=view['mode'], source_rows=view['rows'], displayed_points=view['points'],
                  long_gaps=view['gaps'], fragmented=view['fragmented']))
    fig.update_xaxes(type='date' if view['dates'] else 'linear', range=view['range'], autorange=False,
                     showgrid=True, gridcolor='#36404a', title_font_color='#cbd5e1')
    fig.update_yaxes(gridcolor='#36404a', fixedrange=False, automargin=True)
    if view['dates']:
        fig.update_xaxes(tickformat='%d/%m/%Y<br>%H:%M', hoverformat='%d/%m/%Y %H:%M:%S', nticks=6)
    axis_key = 'xaxis' if panels==1 else f'xaxis{panels}'
    fig.layout[axis_key].update(title_text='Fecha y hora' if view['dates'] else 'Posición en el conjunto validado',
        rangeslider=dict(visible=slider and view['dates'], thickness=.07 if panels==1 else .035,
                         bgcolor='#21313e', bordercolor='#53697a', borderwidth=1))
    return fig


def interactive_time_series_chart(view, variable, fp_limit=None, revision='0'):
    fig = go.Figure()
    label = variable_label(variable, view['units'])
    _add_plotly_series(fig, view, variable, '#38BDF8', label)
    flagged = view['anomalies']
    if flagged:
        fig.add_trace(go.Scattergl(x=flagged['x'],y=flagged['series'][variable],customdata=flagged['ids'],
            mode='markers', name=f"Anomalías ML ({len(flagged['x'])} de {flagged['total']})",
            marker=dict(color='#FB923C',symbol='x',size=7),connectgaps=False,
            hovertemplate='%{x}<br>'+label+': %{y:.6g}<br>Fila de Excel: %{customdata}<extra></extra>'))
    if variable=='factor_potencia' and fp_limit is not None:
        fig.add_hline(y=fp_limit,line_dash='dash',line_color='#F87171',
                      annotation_text=f'Límite FP {fp_limit:.2f}',annotation_position='top right')
    fig.update_yaxes(title_text=label)
    return _plotly_layout(fig,view,'Evolución de '+VARIABLE_LABELS.get(variable,variable),revision)


def interactive_power_profile_chart(view, revision='0'):
    variables = [v for v in ['potencia_reactiva','potencia_activa','potencia_aparente'] if v in view['series']]
    fig=make_subplots(rows=len(variables),cols=1,shared_xaxes=True,vertical_spacing=.10,
                      subplot_titles=[variable_label(v,view['units']) for v in variables])
    for row,(var,color) in enumerate(zip(variables,['#FBBF24','#34D399','#A78BFA']),1):
        _add_plotly_series(fig,view,var,color,variable_label(var,view['units']),row=row)
        fig.update_yaxes(title_text=view['units'].get(var,'Unidad no declarada'),row=row,col=1)
    return _plotly_layout(fig,view,'Perfil de potencias',revision,panels=len(variables))


def interactive_prediction_chart(view, model_name, units=None, revision='0', target='potencia_reactiva',
                                 anomaly_flag=None, error_column=None, threshold_column=None):
    """Compara observado/estimado y resalta en rojo los residuos sobre el umbral."""
    if view['mode'] != 'originales':
        raise ValueError('La gráfica de predicción requiere un periodo con puntos originales, sin resumen.')
    real_col, predicted_col = f'{target}_real', f'{target}_predicha'
    fig=go.Figure()
    _add_plotly_series(fig,view,real_col,'#F8FAFC','Valor observado')
    _add_plotly_series(fig,view,predicted_col,'#A78BFA','Valor estimado',dash='dash')

    if anomaly_flag and anomaly_flag in view['series']:
        flag_values = np.nan_to_num(
            np.asarray(view['series'][anomaly_flag]['y'], dtype=float), nan=0.0
        ).astype(bool)
        if flag_values.any():
            x_values = np.asarray(view['x'], dtype=object)[flag_values].tolist()
            observed = np.asarray(view['series'][real_col]['y'], dtype=float)[flag_values]
            ids = np.asarray(view['ids'], dtype=object)[flag_values]
            errors = (np.asarray(view['series'][error_column]['y'], dtype=float)[flag_values]
                      if error_column and error_column in view['series'] else np.full(flag_values.sum(), np.nan))
            thresholds = (np.asarray(view['series'][threshold_column]['y'], dtype=float)[flag_values]
                          if threshold_column and threshold_column in view['series'] else np.full(flag_values.sum(), np.nan))
            custom = np.column_stack([ids, errors, thresholds])
            xformat = '%{x|%d/%m/%Y %H:%M:%S}' if view['dates'] else 'Posición: %{x}'
            fig.add_trace(go.Scattergl(
                x=x_values, y=observed, customdata=custom,
                mode='markers', name=f'Anomalía potencial por residuo ({int(flag_values.sum())})',
                marker=dict(color='#EF4444', size=9, symbol='circle-open', line=dict(color='#EF4444', width=2)),
                hovertemplate=(xformat + '<br>Valor observado: %{y:.6g}'
                    '<br>Fila de Excel: %{customdata[0]}'
                    '<br>Error absoluto: %{customdata[1]:.6g}'
                    '<br>Umbral residual: %{customdata[2]:.6g}<extra></extra>'),
                connectgaps=False,
            ))
    fig.update_yaxes(title_text=variable_label(target,units))
    return _plotly_layout(fig,view,'Observado frente a estimado · '+model_name+' · '+VARIABLE_LABELS.get(target,target),revision)


def anomaly_scatter_chart(df, interactive=True):
    """FP frente a Q sobre la muestra evaluada por Isolation Forest.

    Marcadores originales sin unir registros.
    La clasificación puede utilizar más variables que las dos representadas.
    """
    method = 'Isolation Forest'
    evaluated = df.loc[df.ml_evaluado]
    flag = evaluated['anomalia_ml'].fillna(False).astype(bool)
    x_label = variable_label('factor_potencia', df.attrs.get('units', {}))
    y_label = variable_label('potencia_reactiva', df.attrs.get('units', {}))
    groups = [(~flag, '#38BDF8', 'No marcado por este detector'),
              (flag, '#FB923C', 'Anomalía potencial')]
    if interactive:
        fig = go.Figure()
        for mask, color, label in groups:
            part = evaluated.loc[mask]
            dates = (part.fecha_hora.dt.strftime('%Y-%m-%d %H:%M:%S').fillna('Sin fecha')
                     if 'fecha_hora' in part else ['Sin fecha'] * len(part))
            ids = part.registro_origen if 'registro_origen' in part else part.index
            custom = list(zip(ids, dates, part['puntaje_anomalia']))
            fig.add_trace(go.Scattergl(x=part.factor_potencia, y=part.potencia_reactiva,
                customdata=custom, mode='markers', name=label,
                marker=dict(color=color, size=6 if mask.equals(flag) else 4, opacity=.7),
                hovertemplate='FP: %{x:.6g}<br>Q: %{y:.6g}<br>Fila de Excel: %{customdata[0]}'
                              '<br>Fecha: %{customdata[1]}<br>Puntaje: %{customdata[2]:.6g}<extra></extra>'))
        fig.update_layout(template='plotly_dark', paper_bgcolor='#17232e', plot_bgcolor='#101820',
            title=method + ' · FP frente a Q', xaxis_title=x_label, yaxis_title=y_label,
            height=470, dragmode='zoom', uirevision=method,
            legend=dict(orientation='h', y=-.25), margin=dict(b=110),
            updatemenus=[dict(type='buttons', direction='right', x=0, y=1.15,
                buttons=[dict(label='Restablecer vista', method='relayout',
                              args=[{'xaxis.autorange':True,'yaxis.autorange':True}])])])
        return fig
    fig, ax = _figure()
    for mask, color, label in groups:
        part = evaluated.loc[mask]
        ax.scatter(part.factor_potencia, part.potencia_reactiva, s=9, alpha=.65, color=color, label=label)
    ax.set(xlabel=x_label, ylabel=y_label, title=method + ' · FP frente a Q')
    return _finish(fig, ax)
