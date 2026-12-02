from __future__ import annotations

from io import BytesIO
from pathlib import Path
import csv
import re
import unicodedata
import pandas as pd
from openpyxl import load_workbook
from .config import COLUMN_ALIASES, CHUNK_ROWS


def normalize_text(value: str) -> str:
    text = unicodedata.normalize('NFD', str(value).strip().lower())
    text = ''.join(c for c in text if unicodedata.category(c) != 'Mn')
    text = re.sub(r'\([^)]*\)|\[[^]]*\]', ' ', text)
    return ' '.join(re.sub(r'[_\-]+', ' ', text).split())


def detect_candidates(df: pd.DataFrame) -> dict[str, list[str]]:
    return {name: [col for col in df.columns if normalize_text(col) in
                   {normalize_text(alias) for alias in aliases + [name]}]
            for name, aliases in COLUMN_ALIASES.items()}


def detect_columns(df: pd.DataFrame) -> dict[str, str | None]:
    return {key: values[0] if len(values) == 1 else None
            for key, values in detect_candidates(df).items()}


def read_uploaded_file(source, filename: str, separator: str | None = None,
                       encoding: str = 'utf-8-sig', decimal: str = '.') -> pd.DataFrame:
   
    buffer = BytesIO(source) if isinstance(source, (bytes, bytearray)) else source
    buffer.seek(0)
    suffix = Path(filename).suffix.lower()
    note = ''
    if suffix == '.csv':
        sample = buffer.read(65536)
        buffer.seek(0)
        if isinstance(sample, bytes):
            import codecs
            sample = codecs.getincrementaldecoder(encoding)().decode(sample, final=False)
        if not sample.strip():
            raise ValueError('El archivo CSV está vacío.')
        if separator is None:
            try:
                separator = csv.Sniffer().sniff(sample, delimiters=',;\t|').delimiter
            except csv.Error:
                separator = ','
        header = next(csv.reader(sample.splitlines(), delimiter=separator))
        if len(header) != len(set(header)):
            raise ValueError('Hay encabezados duplicados. Confirma nombres únicos antes de asociar columnas.')
        try:
            parts = list(pd.read_csv(buffer, sep=separator, encoding=encoding, decimal=decimal,
                                     chunksize=CHUNK_ROWS, keep_default_na=False,
                                     on_bad_lines='error', skip_blank_lines=False))
            frame = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
            del parts
        except pd.errors.EmptyDataError as exc:
            raise ValueError('El CSV no contiene encabezados y registros.') from exc
        frame.index = pd.RangeIndex(start=2, stop=len(frame) + 2, name='fila_excel')
        note = (f'CSV: separador {separator!r}, codificación {encoding}, decimal {decimal!r}; '
                f'bloques de {CHUNK_ROWS:,} filas. La numeración corresponde a las filas del archivo.')
    elif suffix == '.xlsx':
        buffer.seek(0)
        book = load_workbook(buffer, read_only=True, data_only=True)
        try:
            if not book.worksheets:
                raise ValueError('El libro Excel no contiene hojas.')
            sheet = book.worksheets[0]
            iterator = sheet.iter_rows(values_only=True)
            header_values = next(iterator, None)
            if not header_values:
                raise ValueError('La primera hoja no contiene encabezados.')
            width = max(len(header_values), int(sheet.max_column or len(header_values)))
            columns = []
            for index in range(width):
                value = header_values[index] if index < len(header_values) else None
                columns.append(str(value).strip() if value is not None and str(value).strip()
                               else f'Unnamed: {index}')
            body, source_rows = [], []
            for excel_row, values in enumerate(iterator, start=2):
                values = list(values[:width])
                if len(values) < width:
                    values.extend([None] * (width - len(values)))
                if all(value is None or (isinstance(value, str) and not value.strip())
                       for value in values):
                    continue
                body.append(values)
                source_rows.append(excel_row)
            frame = pd.DataFrame(body, columns=columns, dtype=object)
            frame.index = pd.Index(source_rows, dtype='int64', name='fila_excel')
        finally:
            book.close()
        note = 'Excel: se leyó la primera hoja; la fila de Excel se conserva aunque existan filas vacías intermedias.'
    else:
        raise ValueError('Formato no compatible. Utiliza .csv o .xlsx.')
    if frame.empty:
        raise ValueError('El archivo no contiene filas de datos.')
    frame.columns = [str(col) for col in frame.columns]
    if frame.columns.duplicated().any():
        raise ValueError('Hay nombres de columnas repetidos.')
    frame.attrs['lectura'] = note
    frame.attrs['decimal'] = decimal
    return frame


def measurement_units(mapping: dict) -> dict[str, str]:
    """Usa lo declarado por el encabezado; no infiere ni corrige la escala física."""
    result = {}
    units = {'w': 'W', 'kw': 'kW', 'mw': 'MW', 'var': 'var', 'kvar': 'kVAr',
             'mvar': 'MVAr', 'va': 'VA', 'kva': 'kVA', 'mva': 'MVA', 'v': 'V',
             'a': 'A', 'hz': 'Hz', 'wh': 'Wh', 'kwh': 'kWh', '%': '%'}
    for name, source in mapping.items():
        if not source or name in {'fecha_hora', 'equipo', 'estado', 'evento_conocido'}:
            continue
        if name == 'factor_potencia':
            result[name] = 'adimensional'
            continue
        match = re.search(r'[\[(]\s*([^\])]+)\s*[\])]', str(source))
        unit = match.group(1).strip().lower() if match else str(source).strip().lower()
        result[name] = units.get(unit, 'unidad no declarada')
    return result
