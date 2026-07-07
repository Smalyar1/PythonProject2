"""
Автотесты для дашборда криптоактивов.
Покрывает положительные, отрицательные и пограничные сценарии.

Запуск:
    pytest test_dashboard.py -v
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from dashboard import CryptoAnalytics, CryptoDataFetcher, CryptoDashboard


# ==============================================================================
# ФИКСТУРЫ
# ==============================================================================

@pytest.fixture
def sample_data() -> list[dict[str, float | int]]:
    base_ts = 1_700_000_000_000
    return [
        {"timestamp": base_ts + i * 86_400_000, "price": 100.0 + i * 2.0}
        for i in range(30)
    ]


@pytest.fixture
def flat_data() -> list[dict[str, float | int]]:
    base_ts = 1_700_000_000_000
    return [
        {"timestamp": base_ts + i * 86_400_000, "price": 100.0}
        for i in range(10)
    ]


@pytest.fixture
def crash_data() -> list[dict[str, float | int]]:
    base_ts = 1_700_000_000_000
    prices = [100.0, 200.0, 50.0, 80.0, 60.0]
    return [
        {"timestamp": base_ts + i * 86_400_000, "price": p}
        for i, p in enumerate(prices)
    ]


@pytest.fixture
def single_point_data() -> list[dict[str, float | int]]:
    return [{"timestamp": 1_700_000_000_000, "price": 42.0}]


def _mock_response(status_code: int = 200, json_data: dict | None = None) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = json_data or {}
    resp.text = '{"error": "mock"}'
    return resp


# ==============================================================================
# ТЕСТЫ CryptoDataFetcher
# ==============================================================================

class TestCryptoDataFetcher:

    def test_fetch_success(self):
        mock_resp = _mock_response(
            status_code=200,
            json_data={"prices": [[1_700_000_000_000, 42000.0], [1_700_086_400_000, 43000.0]]},
        )
        fetcher = CryptoDataFetcher()
        with patch.object(fetcher._session, "get", return_value=mock_resp) as mock_get:
            result = fetcher.fetch_history_30d("bitcoin")

        assert len(result) == 2
        assert result[0] == {"timestamp": 1_700_000_000_000, "price": 42000.0}
        mock_get.assert_called_once()

    @pytest.mark.parametrize("coin_id", ["bitcoin", "BITCOIN", "  ethereum  "])
    def test_fetch_normalizes_coin_id(self, coin_id: str):
        mock_resp = _mock_response(200, {"prices": [[1, 1.0]]})
        fetcher = CryptoDataFetcher()
        with patch.object(fetcher._session, "get", return_value=mock_resp) as mock_get:
            fetcher.fetch_history_30d(coin_id)

        called_url = mock_get.call_args.args[0]
        assert "bitcoin" in called_url or "ethereum" in called_url
        assert "  " not in called_url

    @pytest.mark.parametrize("bad_id", ["", "   ", None, 123, [], {}])
    def test_fetch_invalid_coin_id(self, bad_id):
        fetcher = CryptoDataFetcher()
        with pytest.raises(ValueError, match="coin_id должен быть непустой строкой"):
            fetcher.fetch_history_30d(bad_id)  # type: ignore[arg-type]

    def test_fetch_404_raises(self):
        mock_resp = _mock_response(404)
        fetcher = CryptoDataFetcher()
        with patch.object(fetcher._session, "get", return_value=mock_resp):
            with pytest.raises(ValueError, match="не найдена"):
                fetcher.fetch_history_30d("nonexistent_coin_xyz")

    def test_fetch_500_raises(self):
        mock_resp = _mock_response(500)
        fetcher = CryptoDataFetcher()
        with patch.object(fetcher._session, "get", return_value=mock_resp):
            with pytest.raises(ValueError, match="статус 500"):
                fetcher.fetch_history_30d("bitcoin")

    def test_fetch_empty_prices_raises(self):
        mock_resp = _mock_response(200, {"prices": []})
        fetcher = CryptoDataFetcher()
        with patch.object(fetcher._session, "get", return_value=mock_resp):
            with pytest.raises(ValueError, match="пустой список цен"):
                fetcher.fetch_history_30d("bitcoin")

    def test_fetch_retries_on_429(self):
        rate_limit = _mock_response(429)
        success = _mock_response(200, {"prices": [[1, 100.0]]})

        fetcher = CryptoDataFetcher()
        fetcher.RETRY_DELAY = 0.0

        with patch.object(
            fetcher._session, "get", side_effect=[rate_limit, success]
        ) as mock_get:
            result = fetcher.fetch_history_30d("bitcoin")

        assert result == [{"timestamp": 1, "price": 100.0}]
        assert mock_get.call_count == 2

    def test_fetch_exhausts_retries(self):
        rate_limit = _mock_response(429)
        fetcher = CryptoDataFetcher()
        fetcher.MAX_RETRIES = 2
        fetcher.RETRY_DELAY = 0.0

        with patch.object(fetcher._session, "get", return_value=rate_limit):
            with pytest.raises(ValueError, match="Не удалось получить данные"):
                fetcher.fetch_history_30d("bitcoin")

    def test_fetch_handles_network_error(self):
        import requests
        fetcher = CryptoDataFetcher()
        fetcher.MAX_RETRIES = 1
        fetcher.RETRY_DELAY = 0.0

        with patch.object(
            fetcher._session, "get", side_effect=requests.ConnectionError("no network")
        ):
            with pytest.raises(ValueError, match="Не удалось получить данные"):
                fetcher.fetch_history_30d("bitcoin")


# ==============================================================================
# ТЕСТЫ CryptoAnalytics
# ==============================================================================

class TestCryptoAnalytics:

    def test_metrics_linear_growth(self, sample_data):
        analytics = CryptoAnalytics(sample_data)
        metrics = analytics.calculate_metrics()

        assert metrics["volatility"] > 0
        assert metrics["max_drawdown"] == 0.0
        assert metrics["roi"] > 0

    def test_metrics_values_are_correct(self):
        data = [
            {"timestamp": 1_000_000, "price": 100.0},
            {"timestamp": 2_000_000, "price": 110.0},
            {"timestamp": 3_000_000, "price": 120.0},
        ]
        analytics = CryptoAnalytics(data)
        metrics = analytics.calculate_metrics()

        assert metrics["roi"] == pytest.approx(20.0, rel=1e-2)
        assert metrics["max_drawdown"] == pytest.approx(0.0, abs=1e-6)

    def test_forecast_returns_correct_length(self, sample_data):
        analytics = CryptoAnalytics(sample_data)
        for days in [1, 5, 10, 30]:
            forecast = analytics.generate_forecast(days=days)
            assert len(forecast) == days

    def test_forecast_values_are_positive(self, crash_data):
        analytics = CryptoAnalytics(crash_data)
        forecast = analytics.generate_forecast(days=10)
        assert all(p >= 0.0 for p in forecast)

    def test_sma_returns_series_of_same_length(self, sample_data):
        analytics = CryptoAnalytics(sample_data)
        sma = analytics.sma(window=7)
        assert isinstance(sma, pd.Series)
        assert len(sma) == len(sample_data)

    def test_dataframe_property_returns_copy(self, sample_data):
        analytics = CryptoAnalytics(sample_data)
        df1 = analytics.dataframe
        df1["price"] = 0.0
        df2 = analytics.dataframe
        assert df2["price"].sum() > 0

    def test_empty_data_raises(self):
        with pytest.raises(ValueError, match="Нельзя создать аналитику на пустых данных"):
            CryptoAnalytics([])

    @pytest.mark.parametrize("bad_days", [0, -1, -100])
    def test_forecast_invalid_days(self, sample_data, bad_days: int):
        analytics = CryptoAnalytics(sample_data)
        with pytest.raises(ValueError, match="days должно быть положительным"):
            analytics.generate_forecast(days=bad_days)

    def test_metrics_flat_prices(self, flat_data):
        analytics = CryptoAnalytics(flat_data)
        metrics = analytics.calculate_metrics()

        assert metrics["volatility"] == pytest.approx(0.0, abs=1e-6)
        assert metrics["max_drawdown"] == pytest.approx(0.0, abs=1e-6)
        assert metrics["roi"] == pytest.approx(0.0, abs=1e-6)

    def test_metrics_crash_drawdown(self, crash_data):
        analytics = CryptoAnalytics(crash_data)
        metrics = analytics.calculate_metrics()

        assert metrics["max_drawdown"] == pytest.approx(75.0, rel=1e-2)
        assert metrics["roi"] == pytest.approx(-40.0, rel=1e-2)

    def test_metrics_single_point(self, single_point_data):
        analytics = CryptoAnalytics(single_point_data)
        metrics = analytics.calculate_metrics()

        assert metrics["roi"] == pytest.approx(0.0, abs=1e-6)
        assert metrics["max_drawdown"] == pytest.approx(0.0, abs=1e-6)
        assert np.isnan(metrics["volatility"])

    def test_forecast_on_single_point(self, single_point_data):
        """Прогноз на одной точке возвращает константу (последнюю цену)."""
        analytics = CryptoAnalytics(single_point_data)
        forecast = analytics.generate_forecast(days=3)

        assert len(forecast) == 3
        # Все значения должны быть равны последней цене (42.0)
        assert all(p == pytest.approx(42.0, abs=1e-6) for p in forecast)

    def test_metrics_very_large_prices(self):
        data = [
            {"timestamp": i * 1000, "price": 60_000.0 + i * 100.0}
            for i in range(30)
        ]
        analytics = CryptoAnalytics(data)
        metrics = analytics.calculate_metrics()

        assert metrics["volatility"] > 0
        assert metrics["roi"] > 0
        assert np.isfinite(metrics["volatility"])

    def test_metrics_very_small_prices(self):
        """Очень маленькие числа (как у SHIB) не ломают расчеты."""
        data = [
            {"timestamp": i * 1000, "price": 0.00001 + i * 0.000001}
            for i in range(30)
        ]
        analytics = CryptoAnalytics(data)
        metrics = analytics.calculate_metrics()

        # Волатильность может быть очень малой, но не отрицательной
        assert metrics["volatility"] >= 0.0
        # ROI должен быть положительным (цена растет)
        assert metrics["roi"] > 0
        # Проверяем, что значения конечны (не NaN, не inf)
        assert np.isfinite(metrics["volatility"])
        assert np.isfinite(metrics["roi"])

    def test_sma_window_larger_than_data(self, single_point_data):
        analytics = CryptoAnalytics(single_point_data)
        sma = analytics.sma(window=100)
        assert len(sma) == 1
        assert sma.iloc[0] == pytest.approx(42.0)


# ==============================================================================
# ТЕСТЫ CryptoDashboard
# ==============================================================================

class TestCryptoDashboard:

    def test_dashboard_instantiates(self):
        dashboard = CryptoDashboard()
        assert dashboard is not None

    def test_coins_mapping_contains_required(self):
        assert "bitcoin" in CryptoDashboard.COINS
        assert "ethereum" in CryptoDashboard.COINS
        assert "solana" in CryptoDashboard.COINS

    def test_chart_options_defined(self):
        assert len(CryptoDashboard.CHART_OPTIONS) >= 2
        assert all(isinstance(opt, str) for opt in CryptoDashboard.CHART_OPTIONS)


# ==============================================================================
# ИНТЕГРАЦИОННЫЕ ТЕСТЫ
# ==============================================================================

class TestIntegration:

    def test_full_pipeline_with_mock(self):
        mock_resp = _mock_response(
            200,
            json_data={
                "prices": [
                    [1_700_000_000_000, 100.0],
                    [1_700_086_400_000, 110.0],
                    [1_700_172_800_000, 120.0],
                    [1_700_259_200_000, 115.0],
                    [1_700_345_600_000, 130.0],
                ]
            },
        )
        fetcher = CryptoDataFetcher()
        with patch.object(fetcher._session, "get", return_value=mock_resp):
            raw = fetcher.fetch_history_30d("bitcoin")

        analytics = CryptoAnalytics(raw)
        metrics = analytics.calculate_metrics()
        forecast = analytics.generate_forecast(days=3)

        assert metrics["roi"] > 0
        assert metrics["max_drawdown"] >= 0
        assert len(forecast) == 3
        assert all(p >= 0 for p in forecast)