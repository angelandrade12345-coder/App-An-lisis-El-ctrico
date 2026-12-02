
import pandas as pd

VARIABLE_LABELS = {
    'factor_potencia': 'Factor de potencia', 'potencia_reactiva': 'Potencia reactiva',
    'potencia_activa': 'Potencia activa', 'potencia_aparente': 'Potencia aparente',
    'voltaje': 'Voltaje', 'corriente': 'Corriente', 'frecuencia': 'Frecuencia',
    'energia': 'Energía', 'thd_v': 'THD de voltaje', 'thd_i': 'THD de corriente',
}
for phase in (1, 2, 3):
    VARIABLE_LABELS[f'voltaje_fase_{phase}'] = f'Voltaje fase {phase}'
    VARIABLE_LABELS[f'corriente_fase_{phase}'] = f'Corriente fase {phase}'
    VARIABLE_LABELS[f'potencia_fase_{phase}'] = f'Potencia activa fase {phase}'


def variable_label(variable, units=None):
    label = VARIABLE_LABELS.get(variable, variable)
    unit = (units or {}).get(variable)
    return f'{label} ({unit})' if unit and unit != 'adimensional' else label


def statistics_table(stats: pd.DataFrame) -> pd.DataFrame:
    table = stats[['promedio', 'desv_estandar', 'minimo', 'mediana', 'maximo']].copy()
    table.columns = ['Promedio', 'Desv. Estándar', 'Mínimo', 'Mediana', 'Máximo']
    table.insert(0, 'Variable', [variable_label(v, stats.attrs.get('units')) for v in stats.index])
    return table.reset_index(drop=True).round(4)



def anomaly_table(df, features=None, limit=None, display=False):
    """Filas marcadas con variables originales, contexto y reglas incumplidas."""
    features = features if features is not None else df.attrs.get('ml', {}).get('variables', [])
    mask = df.get('anomalia_ml', pd.Series(False, index=df.index)).fillna(False)
    indices = df.index[mask]
    if limit is not None:
        indices = indices[:limit]
    temporal = [c for c in df if c.startswith(('fp_media_', 'q_media_'))]
    columns = ['registro_origen', 'fecha_hora', 'equipo', 'estado', 'factor_potencia',
               'potencia_reactiva'] + list(features) + ['fp_anterior', 'q_anterior', 'cambio_fp',
               'cambio_q'] + temporal + ['puntaje_anomalia', 'alerta_fp', 'alerta_q',
               'alerta_electrica', 'criterio_incumplido', 'coincidencia_alerta_ml', 'resultado_ml', 'anomalia_residual',
               'anomalia_combinada', 'resultado_anomalia_combinada']
    columns = [c for c in dict.fromkeys(columns) if c in df]
    table = df.loc[indices, columns].copy()
    if display:
        labels = {'registro_origen': 'Fila de Excel', 'fecha_hora': 'Fecha y hora',
            'equipo': 'Equipo', 'estado': 'Estado', 'puntaje_anomalia': 'Puntaje Isolation Forest',
            'alerta_fp': 'Alerta FP', 'alerta_q': 'Alerta Q', 'alerta_electrica': 'Alerta eléctrica',
            'criterio_incumplido': 'Criterio eléctrico incumplido',
            'coincidencia_alerta_ml': 'Coincide con alerta eléctrica', 'resultado_ml': 'Resultado ML',
            'fp_anterior': 'FP anterior', 'q_anterior': 'Q anterior',
            'cambio_fp': 'Cambio de FP', 'cambio_q': 'Cambio de Q',
            'anomalia_residual': 'Anomalía por residuo', 'anomalia_combinada': 'Anomalía combinada',
            'resultado_anomalia_combinada': 'Resultado combinado'}
        for c in features:
            labels[c] = variable_label(c, df.attrs.get('units', {}))
        labels['factor_potencia'] = variable_label('factor_potencia', df.attrs.get('units', {}))
        labels['potencia_reactiva'] = variable_label('potencia_reactiva', df.attrs.get('units', {}))
        table = table.rename(columns=labels)
    return table
