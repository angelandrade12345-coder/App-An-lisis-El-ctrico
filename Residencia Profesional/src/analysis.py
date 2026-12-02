from __future__ import annotations
import pandas as pd
from .config import NUMERIC_COLUMNS


def descriptive_statistics(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in NUMERIC_COLUMNS if c in df]
    stats = df[cols].describe().T.rename(columns={
        'count': 'registros', 'mean': 'promedio', 'std': 'desv_estandar', 'min': 'minimo',
        '25%': 'q1', '50%': 'mediana', '75%': 'q3', 'max': 'maximo'})
    stats.attrs['units'] = df.attrs.get('units', {})
    return stats


def apply_electrical_rules(df: pd.DataFrame, fp_min: float, reactive_max: float | None = None,
                           q_absolute: bool = False, omit_zero: bool = False) -> pd.DataFrame:
    """Criterios de revisión"""
    out = df.copy()
    zero = out.factor_potencia.eq(0) & out.potencia_reactiva.eq(0)
    for col in ['potencia_activa', 'corriente']:
        if col in out:
            zero &= out[col].eq(0)
    out['registro_cero'] = zero
    out['alerta_fp'] = out.factor_potencia.lt(fp_min) & (~zero if omit_zero else True)
    q = out.potencia_reactiva.abs() if q_absolute else out.potencia_reactiva
    out['alerta_q'] = False if reactive_max is None else q.gt(reactive_max)
    out['alerta_electrica'] = out.alerta_fp | out.alerta_q
    unit = df.attrs.get('units', {}).get('potencia_reactiva', 'unidad no declarada')
    fp_reason = f'FP < {fp_min:g}'
    q_reason = (f"{'|Q|' if q_absolute else 'Q'} > {reactive_max:g} {unit}"
                if reactive_max is not None else 'Límite Q desactivado')
    codes = out.alerta_fp.astype('int8') + 2 * out.alerta_q.astype('int8')
    out['criterio_incumplido'] = codes.map({0: 'Sin límite eléctrico incumplido',
        1: fp_reason, 2: q_reason, 3: fp_reason + '; ' + q_reason}).astype('category')
    out.attrs = dict(df.attrs)
    out.attrs['reglas_electricas'] = {'limite_fp': fp_min, 'limite_q': reactive_max,
        'criterio_q': 'Magnitud |Q|' if q_absolute else 'Q con signo', 'unidad_q': unit,
        'omitir_ceros_alerta_fp': omit_zero}
    return out
