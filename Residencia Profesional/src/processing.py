
from __future__ import annotations

import numpy as np
import pandas as pd
from .config import NUMERIC_COLUMNS, REQUIRED_COLUMNS
from .data_io import measurement_units


def parse_dates(values: pd.Series, mode: str = 'ISO / año-mes-día') -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(values):
        return values.copy()
    text = values.astype('string').str.strip()
    if mode == 'ISO / año-mes-día':
        result = pd.to_datetime(text, format='ISO8601', errors='coerce')
    else:
        # El usuario elige explícitamente cómo interpretar fechas ambiguas.
        result = pd.to_datetime(text, format='mixed', dayfirst=mode == 'Día/mes/año', errors='coerce')
    if not pd.api.types.is_datetime64_any_dtype(result):
        raise ValueError('Las fechas mezclan zonas horarias o formatos incompatibles. Revisa la columna de fecha.')
    if isinstance(result.dtype, pd.DatetimeTZDtype):
        raise ValueError('Esta versión requiere fechas locales sin zona horaria incrustada; no se quitará la zona automáticamente.')
    return result


def numeric_values(values: pd.Series, decimal: str = '.') -> pd.Series:
    if pd.api.types.is_numeric_dtype(values):
        result = pd.to_numeric(values, errors='coerce')
    else:
        text = values.astype('string').str.strip()
        if decimal == ',':
            text = text.str.replace(',', '.', regex=False)
        # No borra letras, unidades, porcentajes ni separadores de miles.
        result = pd.to_numeric(text, errors='coerce')
    return result.astype('float64').replace([np.inf, -np.inf], np.nan)


def clean_data(df: pd.DataFrame, column_map: dict[str, str | None],
               date_mode: str = 'ISO / año-mes-día', decimal: str = '.') -> tuple[pd.DataFrame, dict]:
    mapping = {k: v for k, v in column_map.items() if v}
    missing = [c for c in REQUIRED_COLUMNS if c not in mapping]
    if missing:
        raise ValueError('Faltan columnas obligatorias: ' + ', '.join(missing))
    if len(set(mapping.values())) != len(mapping):
        raise ValueError('Una columna de origen no puede representar dos variables distintas.')
    if any(v not in df for v in mapping.values()):
        raise ValueError('Una columna seleccionada ya no existe en el archivo activo.')
    # Conservar la fila física del archivo asignada por data_io. Si clean_data recibe
    # directamente un DataFrame externo, se asume encabezado en fila 1 y datos desde fila 2.
    if df.index.name == 'fila_excel':
        try:
            source_rows = np.asarray(df.index, dtype=np.int64)
        except (TypeError, ValueError):
            source_rows = np.arange(2, len(df) + 2, dtype=np.int64)
    else:
        source_rows = np.arange(2, len(df) + 2, dtype=np.int64)
    work = df[list(mapping.values())].rename(columns={v: k for k, v in mapping.items()}).copy()
    work.index = pd.RangeIndex(len(work))
    # El identificador coincide con la fila física de Excel/CSV, incluido el encabezado.
    work.insert(0, 'registro_origen', source_rows)
    issues, rejected = [], pd.Series(False, index=work.index)
    missing_required = pd.Series(False, index=work.index)

    def record(mask, variable, reason, excludes=False):
        nonlocal rejected
        if mask.any():
            idx = work.index[mask]
            issues.append(pd.DataFrame({'registro_origen': work.loc[idx, 'registro_origen'].to_numpy(),
                                       'variable': variable, 'motivo': reason,
                                       'excluido_analisis': excludes}))
        if excludes:
            rejected |= mask

    for name in mapping:
        source = work[name]
        blank = source.isna() | source.astype('string').str.strip().eq('').fillna(False) if not pd.api.types.is_numeric_dtype(source) else source.isna()
        if name in NUMERIC_COLUMNS:
            work[name] = numeric_values(source, decimal)
            invalid = work[name].isna() & ~blank
            required = name in REQUIRED_COLUMNS
            record(blank, name, 'Valor ausente', required)
            record(invalid, name, 'No numérico o no finito; no se corrigió', required)
            if required:
                missing_required |= work[name].isna()
        elif name == 'fecha_hora':
            work[name] = parse_dates(source, date_mode)
            record(work[name].isna(), name, 'Fecha ausente o incompatible con el formato elegido', True)
            missing_required |= work[name].isna()

    invalid_fp = work.factor_potencia.notna() & ~work.factor_potencia.between(0, 1)
    record(invalid_fp, 'factor_potencia', 'FP fuera de 0 a 1; revisar escala o convención de signo', True)
    # Duplicados exactos: se contabilizan contra TODAS las columnas, nunca se borran.
    exact_duplicates = df.duplicated(keep='first').to_numpy()
    record(pd.Series(exact_duplicates, index=work.index), 'registro', 'Duplicado completo conservado')
    repeated_dates = 0
    if 'fecha_hora' in work:
        keys = ['fecha_hora'] + (['equipo'] if 'equipo' in work else [])
        mask = work.fecha_hora.notna() & work.duplicated(keys, keep='first')
        repeated_dates = int(mask.sum())
        record(mask, 'fecha_hora', 'Instante repetido conservado; puede tener mediciones diferentes')
    quality = pd.DataFrame(issues[0]) if len(issues) == 1 else (
        pd.concat(issues, ignore_index=True) if issues else
        pd.DataFrame(columns=['registro_origen', 'variable', 'motivo', 'excluido_analisis']))
    report = {'filas_originales': len(work), 'duplicados_detectados': int(exact_duplicates.sum()),
              'filas_con_nulos_obligatorios': int(missing_required.sum()),
              'fp_fuera_rango_0_1': int(invalid_fp.sum()), 'fechas_repetidas': repeated_dates,
              'filas_excluidas': int(rejected.sum()), 'filas_finales': int((~rejected).sum()),
              'incidencias': quality, 'unidades': measurement_units(mapping), 'formato_fecha': date_mode}
    accepted = work.loc[~rejected].copy()
    if 'fecha_hora' in accepted:
        accepted = accepted.sort_values('fecha_hora', kind='stable')
    accepted = accepted.reset_index(drop=True)
    accepted.attrs['units'] = report['unidades']
    accepted.attrs['date_mode'] = date_mode
    return accepted, report


def data_quality_summary(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([{'variable': c, 'tipo': str(df[c].dtype),
                          'nulos': int(df[c].isna().sum()), 'unicos': int(df[c].nunique())}
                         for c in df.columns])


def add_time_features(df: pd.DataFrame, rolling_window: int = 5) -> pd.DataFrame:
    """Rezagos de instantes previos por equipo; reinicio tras huecos >10 minutos.

    Fechas repetidas se promedian SOLO para construir características temporales.
    Las observaciones individuales y sus valores no se sustituyen.
    """
    out = df.copy()
    if out.empty:
        raise ValueError('No hay registros utilizables tras la validación. Revisa las incidencias.')
    has_dates = 'fecha_hora' in out
    if has_dates:
        out['hora'] = out.fecha_hora.dt.hour.astype('int8')
        out['dia_semana'] = out.fecha_hora.dt.dayofweek.astype('int8')
    grouped = out.groupby('equipo', dropna=False, sort=False) if 'equipo' in out else [(None, out)]
    names = ['fp_anterior', 'q_anterior', 'cambio_fp', 'cambio_q', f'fp_media_{rolling_window}',
             f'q_media_{rolling_window}', f'fp_media_prev_{rolling_window}', f'q_media_prev_{rolling_window}']
    for name in names:
        out[name] = np.nan
    for _, rows in grouped:
        base = (rows.groupby('fecha_hora', sort=True)[['factor_potencia', 'potencia_reactiva']].mean()
                if has_dates else rows[['factor_potencia', 'potencia_reactiva']].copy())
        breaks = (base.index.to_series().diff().gt(pd.Timedelta(minutes=10)).cumsum()
                  if has_dates else pd.Series(0, index=base.index))
        derived = pd.DataFrame(index=base.index)
        groups = base.groupby(breaks)
        derived['fp_anterior'] = groups.factor_potencia.shift(1)
        derived['q_anterior'] = groups.potencia_reactiva.shift(1)
        derived[f'fp_media_{rolling_window}'] = groups.factor_potencia.transform(lambda s: s.rolling(rolling_window, min_periods=1).mean())
        derived[f'q_media_{rolling_window}'] = groups.potencia_reactiva.transform(lambda s: s.rolling(rolling_window, min_periods=1).mean())
        derived[f'fp_media_prev_{rolling_window}'] = groups.factor_potencia.transform(lambda s: s.shift(1).rolling(rolling_window, min_periods=1).mean())
        derived[f'q_media_prev_{rolling_window}'] = groups.potencia_reactiva.transform(lambda s: s.shift(1).rolling(rolling_window, min_periods=1).mean())
        for name in derived:
            out.loc[rows.index, name] = (rows.fecha_hora.map(derived[name]).to_numpy() if has_dates else derived[name].to_numpy())
    out['cambio_fp'] = out.factor_potencia - out.fp_anterior
    out['cambio_q'] = out.potencia_reactiva - out.q_anterior
    return out
