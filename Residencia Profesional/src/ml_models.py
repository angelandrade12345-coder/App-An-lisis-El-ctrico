from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from .config import ANOMALY_SAMPLE_LIMIT, REGRESSION_LIMIT

TARGETS = {
    'factor_potencia': 'Factor de potencia',
    'potencia_reactiva': 'Potencia reactiva',
}
BASE_ANOMALY_FEATURES = [
    'factor_potencia', 'potencia_reactiva', 'potencia_activa', 'voltaje', 'corriente'
]

BASE_PREDICTION_FEATURES = [
    'potencia_activa', 'voltaje', 'corriente', 'hora', 'dia_semana',
    'fp_anterior', 'q_anterior',
]
RESIDUAL_QUANTILE = 0.99

def detect_anomalies(df: pd.DataFrame, contamination=.05):
    """Ajusta Isolation Forest"""
    if not df.index.is_unique:
        raise ValueError('Se requiere un índice único por registro.')
    if not 0 < contamination <= .5:
        raise ValueError('La proporción esperada debe ser mayor que 0 y no superar 0.5.')
    sampled = df.sample(n=min(len(df), ANOMALY_SAMPLE_LIMIT), random_state=42).sort_index()
    features = [c for c in BASE_ANOMALY_FEATURES if c in sampled and sampled[c].notna().any()]
    if len(features) < 2 or len(sampled) < 5:
        raise ValueError('Se necesitan al menos 5 registros y dos variables numéricas utilizables.')
    transformer = SimpleImputer(strategy='median')
    values = transformer.fit_transform(sampled[features])
    model = IsolationForest(n_estimators=300, contamination=contamination,
                            random_state=42, n_jobs=-1)
    prediction = model.fit_predict(values)
    score = model.decision_function(values)
    out = df.copy()
    flags = pd.Series(pd.NA, index=df.index, dtype='boolean')
    flags.loc[sampled.index] = prediction == -1
    out['anomalia_ml'] = flags
    out['ml_evaluado'] = flags.notna()
    out['puntaje_anomalia'] = pd.Series(score, index=sampled.index).reindex(df.index)
    out['prediccion_anomalia'] = pd.Series(prediction, index=sampled.index, dtype='Int8').reindex(df.index)
    alerts = df.get('alerta_electrica', pd.Series(False, index=df.index)).astype('boolean')
    out['coincidencia_alerta_ml'] = (flags & alerts).where(out.ml_evaluado, pd.NA)
    status = pd.Series('No evaluado por Isolation Forest', index=out.index, dtype='string')
    status.loc[out.ml_evaluado] = 'No marcado por Isolation Forest'
    status.loc[flags.fillna(False)] = 'Anomalía potencial por Isolation Forest'
    status.loc[out.coincidencia_alerta_ml.fillna(False)] = 'Isolation Forest y alerta eléctrica'
    out['resultado_ml'] = status.astype('category')
    total = int(flags.sum())
    out.attrs = dict(df.attrs)
    out.attrs['ml'] = {
        'metodo': 'Isolation Forest', 'registros_entrenamiento': len(sampled),
        'registros_evaluados': len(sampled), 'registros_totales': len(df),
        'registros_no_evaluados': len(df) - len(sampled), 'anomalias': total,
        'porcentaje_anomalias': float(100 * total / len(sampled)),
        'coincidencias_alerta': int(out.coincidencia_alerta_ml.sum()),
        'contamination': contamination, 'semilla': 42,
        'limite_muestra': ANOMALY_SAMPLE_LIMIT,
        'seleccion': 'Muestra aleatoria sin reemplazo; misma muestra para ajuste y detección',
        'variables': features, 'parametros': model.get_params(),
        'imputacion': 'Mediana ajustada en la muestra; valores originales conservados',
        'ausentes_imputados_por_variable': {c: int(sampled[c].isna().sum()) for c in features},
    }
    return out, features


def combine_anomaly_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Combina residuos e Isolation Forest sin convertir no evaluados en normales.

    Una fila queda positiva si cualquiera de los métodos la marca. Solo queda
    negativa cuando ambos métodos fueron ejecutados y ambos la descartan.
    En los demás casos, el resultado combinado es desconocido (NA).
    """
    out = df.copy()
    residual = out.get('anomalia_residual', pd.Series(pd.NA, index=out.index, dtype='boolean')).astype('boolean')
    isolation = out.get('anomalia_ml', pd.Series(pd.NA, index=out.index, dtype='boolean')).astype('boolean')
    positive = residual.fillna(False) | isolation.fillna(False)
    both_evaluated = residual.notna() & isolation.notna()
    combined = pd.Series(pd.NA, index=out.index, dtype='boolean')
    combined.loc[positive] = True
    combined.loc[both_evaluated & ~positive] = False
    out['anomalia_combinada'] = combined
    status = pd.Series('Pendiente de evaluación por ambos enfoques', index=out.index, dtype='string')
    status.loc[residual.notna() | isolation.notna()] = 'Evaluación parcial; falta un enfoque'
    status.loc[combined.eq(False).fillna(False)] = 'No marcada por ambos enfoques'
    status.loc[combined.eq(True).fillna(False)] = 'Anomalía potencial combinada'
    out['resultado_anomalia_combinada'] = status.astype('category')
    return out


def _prediction_features(df: pd.DataFrame) -> list[str]:
    temporal = [c for c in df.columns if c.startswith(('fp_media_prev_', 'q_media_prev_'))]
    return [c for c in BASE_PREDICTION_FEATURES + temporal
            if c in df.columns and df[c].notna().any()]


def _bounded(frame: pd.DataFrame, limit: int) -> pd.DataFrame:
    if len(frame) <= limit:
        return frame.copy()
    return frame.iloc[np.linspace(0, len(frame) - 1, limit, dtype=int)].copy()


def prediction_partition(df: pd.DataFrame, test_fraction=.25, max_rows=REGRESSION_LIMIT,
                          calibration_fraction=.20):
    """Devuelve entrenamiento, calibración y prueba sin mezclar el orden temporal."""
    if 'fecha_hora' not in df:
        raise ValueError('Selecciona una fecha válida para la separación cronológica.')
    if not .15 <= test_fraction <= .40:
        raise ValueError('La fracción de prueba debe estar entre 0.15 y 0.40.')
    if not .10 <= calibration_fraction <= .35:
        raise ValueError('La fracción de calibración debe estar entre 0.10 y 0.35.')
    required = ['fecha_hora', *TARGETS]
    data = df.dropna(subset=required).sort_values('fecha_hora', kind='stable')
    times = pd.Index(data.fecha_hora.drop_duplicates().sort_values())
    if len(times) < 15:
        raise ValueError('Se necesitan al menos 15 instantes diferentes para separar entrenamiento, calibración y prueba.')

    test_pos = max(3, min(int(len(times) * (1 - test_fraction)), len(times) - 3))
    test_start = times[test_pos]
    development_times = times[:test_pos]
    calibration_pos = max(3, min(int(len(development_times) * (1 - calibration_fraction)), len(development_times) - 5))
    calibration_start = development_times[calibration_pos]

    full_train = data.loc[data.fecha_hora < calibration_start]
    full_calibration = data.loc[(data.fecha_hora >= calibration_start) & (data.fecha_hora < test_start)]
    full_test = data.loc[data.fecha_hora >= test_start]
    if min(full_train.fecha_hora.nunique(), full_calibration.fecha_hora.nunique(),
           full_test.fecha_hora.nunique()) < 3:
        raise ValueError('Una de las particiones tiene menos de tres instantes. Se requieren más datos históricos.')

    max_rows = min(max(int(max_rows), 1000), REGRESSION_LIMIT)
    train_limit = max(5, int(max_rows * (1 - test_fraction) * (1 - calibration_fraction)))
    calibration_limit = max(3, int(max_rows * (1 - test_fraction) * calibration_fraction))
    test_limit = max(3, max_rows - train_limit - calibration_limit)
    train = _bounded(full_train, train_limit)
    calibration = _bounded(full_calibration, calibration_limit)
    test = _bounded(full_test, test_limit)
    features = [c for c in _prediction_features(df) if train[c].notna().any()]
    if len(features) < 1:
        raise ValueError('No hay predictores utilizables. Revisa potencia activa, voltaje, corriente y variables anteriores.')
    info = {
        'inicio_calibracion': str(pd.Timestamp(calibration_start)),
        'inicio_prueba': str(pd.Timestamp(test_start)),
        'instantes_entrenamiento_disponibles': int(full_train.fecha_hora.nunique()),
        'instantes_calibracion_disponibles': int(full_calibration.fecha_hora.nunique()),
        'instantes_prueba_disponibles': int(full_test.fecha_hora.nunique()),
        'entrenamiento_disponible': len(full_train),
        'calibracion_disponible': len(full_calibration),
        'prueba_disponible': len(full_test),
        'limite_registros': max_rows,
        'seleccion': 'Tres tramos cronológicos; subconjuntos equidistantes dentro de cada tramo',
        'fraccion_prueba': test_fraction,
        'fraccion_calibracion_desarrollo': calibration_fraction,
    }
    return train, calibration, test, features, info


def _new_model(name: str):
    if name == 'XGBoost':
        return Pipeline([
            ('imputacion', SimpleImputer(strategy='median')),
            ('modelo', XGBRegressor(
                n_estimators=350, max_depth=4, learning_rate=.04,
                subsample=.85, colsample_bytree=.85, reg_lambda=1.0,
                objective='reg:squarederror', eval_metric='rmse',
                random_state=42, n_jobs=-1, verbosity=0,
            )),
        ])
    if name == 'MLP':
        return Pipeline([
            ('imputacion', SimpleImputer(strategy='median')),
            ('escala', StandardScaler()),
            ('modelo', MLPRegressor(
                hidden_layer_sizes=(32, 16), activation='relu', solver='adam',
                alpha=.001, learning_rate_init=.001, max_iter=600,
                tol=1e-4, n_iter_no_change=30, early_stopping=False,
                random_state=42,
            )),
        ])
    raise ValueError('Modelo no reconocido. Utiliza XGBoost o MLP.')


def _fit_target_model(name: str, x_train: pd.DataFrame, y_train: pd.Series):
    model = _new_model(name)
    y_scaler = None
    target = y_train.to_numpy(dtype=float)
    if name == 'MLP':
        
        y_scaler = StandardScaler()
        target = y_scaler.fit_transform(target.reshape(-1, 1)).ravel()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.fit(x_train, target)
    convergence_warning = any('converge' in str(w.message).lower() for w in caught)
    return model, y_scaler, convergence_warning


def _predict_target(model, y_scaler, features: pd.DataFrame) -> np.ndarray:
    predicted = np.asarray(model.predict(features), dtype=float)
    if y_scaler is not None:
        predicted = y_scaler.inverse_transform(predicted.reshape(-1, 1)).ravel()
    return predicted


def _metrics(real, predicted):
    real = np.asarray(real, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    return {
        'MAE': float(mean_absolute_error(real, predicted)),
        'RMSE': float(np.sqrt(mean_squared_error(real, predicted))),
        'R2': float(r2_score(real, predicted)) if len(real) > 1 and np.unique(real).size > 1 else float('nan'),
    }


def _feature_summary(model, name: str, features: list[str]) -> pd.DataFrame:
    fitted = model.named_steps['modelo']
    if name == 'XGBoost' and hasattr(fitted, 'feature_importances_'):
        values = fitted.feature_importances_
        label = 'importancia del modelo'
    elif name == 'MLP' and getattr(fitted, 'coefs_', None):
        values = np.mean(np.abs(fitted.coefs_[0]), axis=1)
        label = 'magnitud media de pesos de primera capa (no es SHAP)'
    else:
        return pd.DataFrame(columns=['variable', 'valor'])
    result = pd.DataFrame({'variable': features, label: values})
    return result.sort_values(label, ascending=False).reset_index(drop=True)


def chronological_prediction(df: pd.DataFrame, model_name='XGBoost', test_fraction=.25,
                             max_rows=REGRESSION_LIMIT, residual_quantile=RESIDUAL_QUANTILE):
    """Entrena un modelo para FP y Q; calibra residuos y evalúa en un tramo futuro."""
    if not 0.80 <= residual_quantile <= 0.999:
        raise ValueError('El cuantil del umbral de residuos debe estar entre 0.80 y 0.999.')
    train, calibration, test, features, info = prediction_partition(df, test_fraction, max_rows)
    results = test[['registro_origen', 'fecha_hora'] + features].copy()
    target_models, metrics, thresholds, convergence = {}, {}, {}, {}

    for target, label in TARGETS.items():
        model, y_scaler, warning_flag = _fit_target_model(model_name, train[features], train[target])
        calibration_pred = _predict_target(model, y_scaler, calibration[features])
        test_pred = _predict_target(model, y_scaler, test[features])
        calibration_abs_error = np.abs(calibration[target].to_numpy(dtype=float) - calibration_pred)
        threshold = float(np.quantile(calibration_abs_error, residual_quantile))
        residual = test[target].to_numpy(dtype=float) - test_pred
        absolute = np.abs(residual)
        results[f'{target}_real'] = test[target].to_numpy(dtype=float)
        results[f'{target}_predicha'] = test_pred
        results[f'{target}_residuo'] = residual
        results[f'{target}_error_absoluto'] = absolute
        results[f'umbral_error_{target}'] = threshold
        results[f'anomalia_residual_{target}'] = absolute > threshold
        metrics[target] = _metrics(test[target], test_pred)
        thresholds[target] = {
            'umbral_error_absoluto': threshold,
            'cuantil': residual_quantile,
            'filas_calibracion': len(calibration),
            'error_calibracion_mediano': float(np.median(calibration_abs_error)),
        }
        target_models[target] = {'model': model, 'target_scaler': y_scaler,
                                 'label': label, 'features': features}
        convergence[target] = warning_flag

    results['anomalia_residual'] = (
        results['anomalia_residual_factor_potencia'] |
        results['anomalia_residual_potencia_reactiva']
    )
    if model_name == 'XGBoost':
        importance = _feature_summary(target_models['potencia_reactiva']['model'], model_name, features)
        importance_fp = _feature_summary(target_models['factor_potencia']['model'], model_name, features)
    else:
        importance = _feature_summary(target_models['potencia_reactiva']['model'], model_name, features)
        importance_fp = _feature_summary(target_models['factor_potencia']['model'], model_name, features)

    return {
        'model_name': model_name, 'models': target_models, 'features': features,
        'metrics': metrics, 'results': results, 'importance': importance,
        'importance_factor_potencia': importance_fp,
        'train_rows': len(train), 'calibration_rows': len(calibration),
        'test_rows': len(test), 'partition': info, 'test_fraction': test_fraction,
        'residual_thresholds': thresholds, 'residual_quantile': residual_quantile,
        'convergence_warning': convergence,
        'training_rows_available': train.shape[0],
    }


def time_series_cv(df: pd.DataFrame, model_name='XGBoost', n_splits=3,
                   test_fraction=.25, max_rows=REGRESSION_LIMIT):
    """Validación temporal expansiva dentro del tramo anterior a la prueba final."""
    train, calibration, _, features, info = prediction_partition(df, test_fraction, max_rows)
    development = pd.concat([train, calibration]).sort_values('fecha_hora', kind='stable')
    times = pd.Index(development.fecha_hora.drop_duplicates().sort_values())
    if len(times) < (n_splits + 1) * 3:
        raise ValueError('No hay suficientes instantes para la validación temporal interna.')
    rows = []
    splitter = TimeSeriesSplit(n_splits=n_splits)
    for fold, (fit_idx, val_idx) in enumerate(splitter.split(times), 1):
        fit_times, val_times = times[fit_idx], times[val_idx]
        fit = development.loc[development.fecha_hora.isin(fit_times)]
        validation = development.loc[development.fecha_hora.isin(val_times)]
        usable = [c for c in features if fit[c].notna().any()]
        for target in TARGETS:
            model, scaler, _ = _fit_target_model(model_name, fit[usable], fit[target])
            predicted = _predict_target(model, scaler, validation[usable])
            rows.append({
                'Modelo': model_name, 'Objetivo': TARGETS[target], 'fold': fold,
                'entrenamiento': len(fit), 'validacion': len(validation),
                'fin_entrenamiento': fit.fecha_hora.max(),
                'inicio_validacion': validation.fecha_hora.min(),
                'fin_validacion': validation.fecha_hora.max(),
                'inicio_prueba_final': info['inicio_prueba'],
                **_metrics(validation[target], predicted),
            })
    return pd.DataFrame(rows)
