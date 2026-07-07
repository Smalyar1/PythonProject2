"""
P2P-работа: «Разработка дашборда для аналитики и прогнозирования криптоактивов»

Интерактивный веб-дашборд на Streamlit, который:
  1) загружает исторические данные о цене криптовалют с CoinGecko API,
  2) считает базовые аналитические метрики (волатильность, максимальную
     просадку, ROI),
  3) строит интерактивные графики на Plotly,
  4) делает простейший линейный прогноз цены на N дней вперёд.

Запуск:
    streamlit run crypto_dashboard.py

Требования: Python 3.12+, streamlit, plotly, numpy, requests.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone

import numpy as np
import plotly.graph_objects as go
import requests
import streamlit as st

COINGECKO_BASE_URL = "https://api.coingecko.com/api/v3"
SUPPORTED_COINS: tuple[str, ...] = ("bitcoin", "ethereum", "solana")


class CryptoDataFetcher:
    """Отвечает за интеграцию с CoinGecko API и первичную обработку данных."""

    def __init__(self, base_url: str = COINGECKO_BASE_URL, timeout: float = 10.0) -> None:
        self.base_url = base_url
        self.timeout = timeout

    def fetch_history_30d(self, coin_id: str) -> list[dict[str, float | int]]:
        """
        Загружает историю цены за последние 30 дней для монеты ``coin_id``.

        Возвращает список словарей вида
            {"timestamp": <unix_ms:int>, "price": <close_price:float>}

        Raises:
            ValueError: если coin_id некорректен (пустой / не строка) или
                        если CoinGecko вернул статус, отличный от 200.
        """
        if not isinstance(coin_id, str) or not coin_id.strip():
            raise ValueError("coin_id должен быть непустой строкой, например 'bitcoin'")

        url = f"{self.base_url}/coins/{coin_id}/market_chart"
        params = {"vs_currency": "usd", "days": 30}

        # Простейшая устойчивость к rate-limit CoinGecko (HTTP 429):
        # делаем до 3 попыток с небольшой паузой.
        last_status: int | None = None
        for attempt in range(3):
            try:
                response = requests.get(url, params=params, timeout=self.timeout)
            except requests.RequestException as exc:
                raise ValueError(f"Ошибка сети при запросе к CoinGecko: {exc}") from exc

            last_status = response.status_code
            if response.status_code == 200:
                break
            if response.status_code == 429 and attempt < 2:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise ValueError(
                f"CoinGecko API вернул статус {response.status_code} для монеты '{coin_id}'"
            )

        if last_status != 200:
            raise ValueError(f"Не удалось получить данные для '{coin_id}' (статус {last_status})")

        payload = response.json()
        raw_prices = payload.get("prices")
        if not raw_prices:
            raise ValueError(f"CoinGecko не вернул данные о цене для '{coin_id}'")

        return [
            {"timestamp": int(timestamp_ms), "price": float(price)}
            for timestamp_ms, price in raw_prices
        ]


class CryptoAnalytics:
    """Реализует аналитическую и прогнозную логику поверх истории цены."""

    def __init__(self, data: list[dict[str, float | int]]) -> None:
        if not data:
            raise ValueError("Список данных для анализа не может быть пустым")
        self.data = data
        self.prices: np.ndarray = np.array([point["price"] for point in data], dtype=float)

    def calculate_metrics(self) -> dict[str, float]:
        """
        Считает ключевые показатели за период:
          - volatility: стандартное отклонение цены (в долларах)
          - max_drawdown: максимальная просадка от пика до минимума, %
          - roi: доходность за период, %
        """
        volatility = float(np.std(self.prices))

        running_max = np.maximum.accumulate(self.prices)
        drawdowns = (self.prices - running_max) / running_max
        max_drawdown = float(drawdowns.min() * 100)  # отрицательное или 0 число

        roi = float((self.prices[-1] - self.prices[0]) / self.prices[0] * 100)

        return {
            "volatility": volatility,
            "max_drawdown": max_drawdown,
            "roi": roi,
        }

    def generate_forecast(self, days: int = 5) -> list[float]:
        """
        Строит линейный тренд методом наименьших квадратов (np.polyfit,
        степень 1) по всей истории и экстраполирует его на ``days`` дней вперёд.
        """
        if days <= 0:
            raise ValueError("days должно быть положительным целым числом")

        x = np.arange(len(self.prices))
        slope, intercept = np.polyfit(x, self.prices, 1)

        future_x = np.arange(len(self.prices), len(self.prices) + days)
        forecast = slope * future_x + intercept
        return [float(value) for value in forecast]


class CryptoDashboard:
    """Отвечает за рендеринг веб-страницы Streamlit."""

    def __init__(self) -> None:
        self.fetcher = CryptoDataFetcher()

    @staticmethod
    @st.cache_data(ttl=300, show_spinner=False)
    def _load_data(coin_id: str) -> list[dict[str, float | int]]:
        """Кэшированная загрузка данных (5 минут), чтобы не упираться в rate limit."""
        return CryptoDataFetcher().fetch_history_30d(coin_id)

    @staticmethod
    def _sma(prices: np.ndarray, window: int = 7) -> np.ndarray:
        """Простая скользящая средняя (SMA) с заполнением NaN в начале ряда."""
        sma = np.full_like(prices, fill_value=np.nan, dtype=float)
        for i in range(window - 1, len(prices)):
            sma[i] = prices[i - window + 1 : i + 1].mean()
        return sma

    def _plot_history_with_sma(self, timestamps: list[datetime], prices: np.ndarray) -> go.Figure:
        sma7 = self._sma(prices, window=7)

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=timestamps, y=prices, name="Цена", mode="lines"))
        fig.add_trace(go.Scatter(x=timestamps, y=sma7, name="SMA-7", mode="lines"))
        fig.update_layout(
            title="История цены за 30 дней со скользящим средним",
            xaxis_title="Дата",
            yaxis_title="Цена, USD",
            legend=dict(orientation="h"),
        )
        return fig

    def _plot_forecast(
        self,
        timestamps: list[datetime],
        prices: np.ndarray,
        forecast: list[float],
        forecast_days: int,
    ) -> go.Figure:
        last_ts = timestamps[-1]
        step = timestamps[-1] - timestamps[-2] if len(timestamps) > 1 else None
        if step is None:
            future_timestamps = [last_ts] * forecast_days
        else:
            future_timestamps = [last_ts + step * (i + 1) for i in range(forecast_days)]

        # соединяем историю с прогнозом одной точкой, чтобы линии не рвались
        bridge_x = [timestamps[-1]] + future_timestamps
        bridge_y = [prices[-1]] + forecast

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=timestamps, y=prices, name="История", mode="lines"))
        fig.add_trace(
            go.Scatter(
                x=bridge_x,
                y=bridge_y,
                name=f"Прогноз на {forecast_days} дн.",
                mode="lines+markers",
                line=dict(dash="dash"),
            )
        )
        fig.update_layout(
            title="История цены и прогноз",
            xaxis_title="Дата",
            yaxis_title="Цена, USD",
            legend=dict(orientation="h"),
        )
        return fig

    def run(self) -> None:
        st.set_page_config(page_title="Crypto Analytics Dashboard", layout="wide")
        st.title("📊 Дашборд аналитики и прогнозирования криптоактивов")

        coin_id = st.selectbox("Выберите монету", options=SUPPORTED_COINS, index=0)

        with st.sidebar:
            st.header("Настройки")
            chart_choice = st.radio(
                "Какой график показать?",
                options=("История + SMA-7", "Прогноз"),
            )
            forecast_days = st.slider("Горизонт прогноза, дней", min_value=1, max_value=14, value=5)

        try:
            with st.spinner("Загружаем данные с CoinGecko..."):
                raw_data = self._load_data(coin_id)
        except ValueError as exc:
            st.error(f"Не удалось загрузить данные: {exc}")
            return

        analytics = CryptoAnalytics(raw_data)
        metrics = analytics.calculate_metrics()
        forecast = analytics.generate_forecast(days=forecast_days)

        timestamps = [
            datetime.fromtimestamp(point["timestamp"] / 1000, tz=timezone.utc)
            for point in raw_data
        ]
        prices = analytics.prices

        col1, col2, col3 = st.columns(3)
        col1.metric("Волатильность (σ), USD", f"{metrics['volatility']:.2f}")
        col2.metric("Макс. просадка", f"{metrics['max_drawdown']:.2f}%")
        col3.metric("ROI за 30 дней", f"{metrics['roi']:.2f}%")

        match chart_choice:
            case "История + SMA-7":
                fig = self._plot_history_with_sma(timestamps, prices)
            case "Прогноз":
                fig = self._plot_forecast(timestamps, prices, forecast, forecast_days)
            case _:
                st.warning("Неизвестный тип графика")
                return

        st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    CryptoDashboard().run()
