import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st


MADRID_URL = "https://meteometrics.rlopez.org/clean-historical-data/MAD"
LONDON_URL = "https://meteometrics.rlopez.org/clean-historical-data/LON"

CITY_COLORS = {
    "Madrid": "#E53935",
    "London": "#1E88E5",
}

MONTH_NAMES = {
    1: "Ene",
    2: "Feb",
    3: "Mar",
    4: "Abr",
    5: "May",
    6: "Jun",
    7: "Jul",
    8: "Ago",
    9: "Sep",
    10: "Oct",
    11: "Nov",
    12: "Dic",
}


@st.cache_data(ttl=3600)
def load_data():
    # Las peticiones separadas permiten identificar claramente los datos de cada ciudad.
    madrid_response = requests.get(MADRID_URL, timeout=30)
    madrid_response.raise_for_status()

    london_response = requests.get(LONDON_URL, timeout=30)
    london_response.raise_for_status()

    madrid = pd.json_normalize(madrid_response.json())
    madrid["city"] = "Madrid"

    london = pd.json_normalize(london_response.json())
    london["city"] = "London"

    # Se concatenan en df_total y se aplican conversiones vectorizadas.
    df_total = pd.concat([madrid, london], ignore_index=True)

    temperature_columns = [
        "metrics.temperature.max",
        "metrics.temperature.avg",
        "metrics.temperature.min",
    ]
    fahrenheit_mask = df_total["metrics.temperature.unit"].eq("F")
    df_total.loc[fahrenheit_mask, temperature_columns] = (
        df_total.loc[fahrenheit_mask, temperature_columns].sub(32).mul(5).div(9)
    )
    df_total.loc[fahrenheit_mask, "metrics.temperature.unit"] = "C"

    inches_mask = df_total["metrics.precipitation.unit"].eq("inches")
    df_total.loc[inches_mask, "metrics.precipitation.avg"] = (
        df_total.loc[inches_mask, "metrics.precipitation.avg"].mul(25.4)
    )
    df_total.loc[inches_mask, "metrics.precipitation.unit"] = "mm"

    df_total["month_name"] = df_total["month"].map(MONTH_NAMES)
    df_total["thermal_range"] = (
        df_total["metrics.temperature.max"]
        - df_total["metrics.temperature.min"]
    )
    df_total = df_total.sort_values(
        ["city", "year", "month"],
    ).reset_index(drop=True)

    df_total["cumulative_rain_year"] = df_total.groupby(
        ["city", "year"],
        sort=False,
    )["metrics.precipitation.avg"].cumsum()

    df_total["kpi.heat_stress_index"] = (
        df_total["metrics.temperature.max"]
        / df_total["metrics.precipitation.avg"].replace(0, pd.NA)
    )

    temperature_by_city = df_total.groupby("city")["metrics.temperature.avg"]
    df_total["kpi.temp_zscore"] = temperature_by_city.transform(
        lambda values: (values - values.mean()) / values.std(ddof=1)
    )
    return df_total


def create_range_chart(df_total):
    fig = go.Figure()
    df_total = df_total.copy()
    df_total["date"] = pd.to_datetime(
        df_total["year"].astype(str)
        + "-"
        + df_total["month"].astype(str).str.zfill(2)
        + "-01"
    )

    for city in ["Madrid", "London"]:
        city_data = df_total[df_total["city"] == city].sort_values("date")
        color = CITY_COLORS[city]

        fig.add_trace(
            go.Scatter(
                x=city_data["date"],
                y=city_data["metrics.temperature.max"],
                name=f"{city} máxima",
                mode="lines",
                line={"width": 1, "color": color},
                opacity=0.45,
                hovertemplate="%{x|%Y-%m}: %{y:.1f} °C<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=city_data["date"],
                y=city_data["metrics.temperature.min"],
                name=f"{city} banda",
                mode="lines",
                line={"width": 0, "color": color},
                fill="tonexty",
                fillcolor=color,
                opacity=0.16,
                hovertemplate="%{x|%Y-%m}: %{y:.1f} °C<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=city_data["date"],
                y=city_data["metrics.temperature.avg"],
                name=f"{city} media",
                mode="lines",
                line={"width": 2.5, "color": color},
                hovertemplate="%{x|%Y-%m}: %{y:.1f} °C<extra></extra>",
            )
        )

    fig.update_layout(
        title="Evolución mensual y banda de temperaturas",
        xaxis_title="Fecha",
        yaxis_title="Temperatura (°C)",
        template="plotly_white",
        hovermode="x unified",
        legend={"orientation": "h", "y": -0.22},
        margin={"l": 50, "r": 30, "t": 70, "b": 80},
    )
    return fig


def create_radar_chart(df_total):
    # Los perfiles mensuales promedian todos los años disponibles.
    monthly = df_total.groupby(
        ["city", "month", "month_name"],
        as_index=False,
    ).agg(
        temperature=("metrics.temperature.avg", "mean"),
        precipitation=("metrics.precipitation.avg", "mean"),
    )
    monthly = monthly.sort_values(["city", "month"])

    # Las métricas se normalizan a 0-100 para que compartan una escala
    # legible; el hover conserva los valores reales.
    for column in ["temperature", "precipitation"]:
        minimum = monthly[column].min()
        maximum = monthly[column].max()
        monthly[f"{column}_normalized"] = (
            (monthly[column] - minimum) / (maximum - minimum) * 100
            if maximum != minimum
            else 0
        )

    fig = go.Figure()
    for city in ["Madrid", "London"]:
        city_data = monthly[monthly["city"] == city]
        color = CITY_COLORS[city]

        fig.add_trace(
            go.Scatterpolar(
                r=city_data["temperature_normalized"].tolist(),
                theta=city_data["month_name"].tolist(),
                name=f"{city} - temperatura",
                mode="lines+markers",
                line={"color": color, "width": 3},
                fill="toself",
                fillcolor=color,
                opacity=0.25,
                customdata=city_data["temperature"].tolist(),
                hovertemplate="%{theta}: %{customdata:.1f} °C<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatterpolar(
                r=city_data["precipitation_normalized"].tolist(),
                theta=city_data["month_name"].tolist(),
                name=f"{city} - precipitación",
                mode="lines+markers",
                line={"color": color, "width": 2, "dash": "dash"},
                customdata=city_data["precipitation"].tolist(),
                hovertemplate="%{theta}: %{customdata:.1f} mm<extra></extra>",
            )
        )

    fig.update_layout(
        title="Perfil climático mensual normalizado",
        template="plotly_white",
        polar={
            "radialaxis": {
                "visible": True,
                "range": [0, 100],
                "ticksuffix": "%",
            }
        },
        legend={"orientation": "h", "y": -0.18},
        margin={"l": 60, "r": 60, "t": 70, "b": 80},
    )
    return fig, monthly


st.set_page_config(
    page_title="Dashboard climático Madrid-Londres",
    layout="wide",
)

st.title("Dashboard climático: Madrid y Londres")

try:
    df_total = load_data()

    st.subheader("Resumen instantáneo")
    latest_year = int(df_total["year"].max())
    st.caption(f"Datos hasta el año {latest_year}")

    summary_columns = st.columns(2)
    for column, city in zip(summary_columns, ["Madrid", "London"]):
        city_latest = df_total[
            (df_total["city"] == city)
            & (df_total["year"] == latest_year)
        ]

        with column:
            st.markdown(
                f"<h3 style='color:{CITY_COLORS[city]}'>{city}</h3>",
                unsafe_allow_html=True,
            )
            metric_columns = st.columns(4)
            metric_columns[0].metric(
                "Temp. máxima",
                f"{city_latest['metrics.temperature.max'].mean():.1f} °C",
            )
            metric_columns[1].metric(
                "Temp. media",
                f"{city_latest['metrics.temperature.avg'].mean():.1f} °C",
            )
            metric_columns[2].metric(
                "Precipitación",
                f"{city_latest['metrics.precipitation.avg'].sum():.1f} mm",
            )
            metric_columns[3].metric(
                "Oscilación media",
                f"{city_latest['thermal_range'].mean():.1f} °C",
            )

    st.divider()

    st.subheader("Evolución de temperaturas")
    range_chart = create_range_chart(df_total)
    st.plotly_chart(range_chart, use_container_width=True)

    madrid_range = df_total[df_total["city"] == "Madrid"]["thermal_range"].mean()
    london_range = df_total[df_total["city"] == "London"]["thermal_range"].mean()
    st.markdown(
        f"""
        **Interpretación de la banda de rango:** Madrid presenta una oscilación
        térmica media de **{madrid_range:.1f} °C**, frente a
        **{london_range:.1f} °C** en Londres. Por tanto, Madrid muestra variaciones
        diarias más amplias, mientras que Londres mantiene un clima más moderado.
        """
    )

    st.subheader("Perfil climático mensual")
    radar_chart, monthly_profile = create_radar_chart(df_total)
    st.plotly_chart(radar_chart, use_container_width=True)

    for city in ["Madrid", "London"]:
        city_profile = monthly_profile[
            monthly_profile["city"] == city
        ].sort_values("month")
        hottest_month = city_profile.loc[
            city_profile["temperature"].idxmax(),
            "month_name",
        ]
        wettest_month = city_profile.loc[
            city_profile["precipitation"].idxmax(),
            "month_name",
        ]
        hottest_value = city_profile["temperature"].max()
        wettest_value = city_profile["precipitation"].max()

        st.markdown(
            f"""
            **Interpretación para {city}:** el mes más cálido del perfil histórico
            es **{hottest_month}** ({hottest_value:.1f} °C de media) y el mes
            con mayor precipitación media es **{wettest_month}**
            ({wettest_value:.1f} mm).
            """
        )

except requests.exceptions.RequestException as exc:
    st.error(f"No se pudieron descargar los datos climáticos: {exc}")
except Exception as exc:
    st.error(f"Error al crear el dashboard: {exc}")
