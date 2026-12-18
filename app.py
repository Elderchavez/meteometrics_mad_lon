import pandas as pd
import requests


url_mad = "https://meteometrics.rlopez.org/clean-historical-data/MAD"
url_lon = "https://meteometrics.rlopez.org/clean-historical-data/LON"

try:
    response_mad = requests.get(url_mad, timeout=30)
    response_mad.raise_for_status()
    raw_data_madrid = response_mad.json()

    response_lon = requests.get(url_lon, timeout=30)
    response_lon.raise_for_status()
    raw_data_londres = response_lon.json()

    df_madrid = pd.json_normalize(raw_data_madrid)
    df_madrid["city"] = "Madrid"

    df_londres = pd.json_normalize(raw_data_londres)
    df_londres["city"] = "London"

    df = pd.concat([df_madrid, df_londres], ignore_index=True)

    # Vectorizamos: solo los registros marcados como F se convierten a C.
    temperature_columns = [
        "metrics.temperature.max",
        "metrics.temperature.avg",
        "metrics.temperature.min",
    ]
    fahrenheit_mask = df["metrics.temperature.unit"].eq("F")
    df.loc[fahrenheit_mask, temperature_columns] = (
        df.loc[fahrenheit_mask, temperature_columns].sub(32).mul(5).div(9)
    )

    # Una vez convertidas las temperaturas, la etiqueta pasa a ser C.
    df.loc[fahrenheit_mask, "metrics.temperature.unit"] = "C"

    # Vectorizamos: solo la precipitación expresada en pulgadas se pasa a mm.
    inches_mask = df["metrics.precipitation.unit"].eq("inches")
    df.loc[inches_mask, "metrics.precipitation.avg"] = (
        df.loc[inches_mask, "metrics.precipitation.avg"].mul(25.4)
    )

    # Se actualiza la unidad correspondiente a la conversión realizada.
    df.loc[inches_mask, "metrics.precipitation.unit"] = "mm"

    # df_total será el dataframe unificado y normalizado usado para enriquecimiento.
    df_total = df.copy()

    # Oscilación térmica: diferencia vectorizada entre máximo y mínimo mensual.
    df_total["thermal_range"] = (
        df_total["metrics.temperature.max"]
        - df_total["metrics.temperature.min"]
    )

    # Ordenamos por ciudad, año y mes para que la suma anual siga enero-diciembre.
    df_total = df_total.sort_values(
        ["city", "year", "month"],
        ascending=[True, True, True],
    ).reset_index(drop=True)

    # Acumulado mensual de lluvia dentro de cada ciudad y año.
    df_total["cumulative_rain_year"] = df_total.groupby(
        ["city", "year"],
        sort=False,
    )["metrics.precipitation.avg"].cumsum()

    # KPI de estrés térmico: máximo dividido entre la lluvia media del mes.
    # Los ceros se sustituyen temporalmente por NaN para evitar una división por cero.
    df_total["kpi.heat_stress_index"] = (
        df_total["metrics.temperature.max"]
        / df_total["metrics.precipitation.avg"].replace(0, pd.NA)
    )

    # Z-score mensual respecto a la media histórica de cada ciudad.
    temperature_by_city = df_total.groupby("city")["metrics.temperature.avg"]
    df_total["kpi.temp_zscore"] = temperature_by_city.transform(
        lambda values: (values - values.mean()) / values.std(ddof=1)
    )

    print(df_total)

except requests.exceptions.RequestException as e:
    print(f"Error en la petición: {e}")