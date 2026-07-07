"""
Автотесты для «crypto_dashboard.py» (P2P-задание: дашборд аналитики
и прогнозирования криптоактивов).

Как запускать:
    pytest test_crypto_dashboard.py -v

Что покрыто и почему именно так:

1. CryptoDataFetcher
   Мы НИКОГДА не ходим в реальный CoinGecko API из тестов — это сделало бы
   тесты нестабильными (зависящими от сети и rate-limit) и медленными.
   Вместо этого мы подменяем (мокаем) функцию `requests.get`, которую
   использует `crypto_dashboard.py`, и подсовываем ей заранее заготовленный
   ответ. Так тест проверяет ТОЛЬКО логику самого класса, а не CoinGecko.

2. CryptoAnalytics
   Все метрики считаются на "руками" заготовленных числовых рядах, для
   которых мы заранее вычислили ожидаемый результат (волатильность,
   максимальную просадку, ROI, прогноз). Это даёт детерминированные тесты:
   один и тот же вход всегда даёт один и тот же ожидаемый выход.

3. CryptoDashboard
   Методы, которые НЕ обращаются к Streamlit API напрямую (`_sma`,
   `_plot_history_with_sma`, `_plot_forecast`), тестируются как обычные
   функции. Полный прогон `run()` (реальный рендер страницы) — опциональный
   smoke-тест через `streamlit.testing.v1.AppTest`; он пропускается
   (skip), если в окружении нет этой возможности Streamlit, чтобы не ломать
   весь набор тестов из-за отсутствия одной опциональной фичи.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
import requests

from crypto_dashboard import (
    CryptoAnalytics,
    CryptoDataFetcher,
    CryptoDashboard,
    SUPPORTED_COINS,
)


# ======================================================================
# Вспомогательные объекты, которыми мы подменяем реальные HTTP-ответы
# ======================================================================


class FakeResponse:
    """
    Лёгкая замена объекта `requests.Response`.

    В реальном коде `CryptoDataFetcher.fetch_history_30d` использует только
    два атрибута ответа: `.status_code` и `.json()`. Поэтому нашей заглушке
    достаточно реализовать ровно эти два интерфейса — этого хватает, чтобы
    полностью подменить сетевой вызов, не поднимая настоящий HTTP-сервер.
    """

    def __init__(self, status_code: int, payload: dict | None = None) -> None:
        self.status_code = status_code
        self._payload = payload or {}

    def json(self) -> dict:
        return self._payload


def make_market_chart_payload(prices: list[tuple[int, float]]) -> dict:
    """
    Собирает JSON-полезную нагрузку в формате, который реально отдаёт
    CoinGecko для эндпоинта /coins/{id}/market_chart:
        {"prices": [[timestamp_ms, price], ...], "market_caps": [...], ...}
    Нам для тестов важен только ключ "prices".
    """
    return {"prices": [[ts, price] for ts, price in prices]}


# ======================================================================
# ТЕСТЫ: CryptoDataFetcher
# ======================================================================


class TestCryptoDataFetcher:
    """
    Проверяем контракт метода `fetch_history_30d`:
      - корректный ответ 200 -> правильно распарсенный список словарей;
      - невалидный coin_id -> ValueError (ещё ДО похода в сеть);
      - статус != 200 -> ValueError;
      - устойчивость к rate-limit (HTTP 429) с ретраями;
      - сетевые ошибки (таймаут/обрыв соединения) -> ValueError;
      - пустой/битый payload -> ValueError.
    """

    def test_valid_response_is_parsed_into_list_of_dicts(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """
        Шаг 1 (Arrange). Готовим "сырой" ответ CoinGecko: два ценовых
        замера с конкретными timestamp'ами (в миллисекундах) и ценами.
        Шаг 2 (Arrange). Подменяем `requests.get` так, чтобы он ничего не
        отправлял по сети, а сразу возвращал наш FakeResponse со статусом
        200 и заготовленным payload'ом.
        Шаг 3 (Act). Вызываем тестируемый метод `fetch_history_30d`.
        Шаг 4 (Assert). Проверяем, что результат — это ИМЕННО список
        словарей {"timestamp": int, "price": float}, в том же порядке и
        с теми же значениями, что были в исходном payload'е. Это доказывает,
        что метод корректно "разворачивает" пары [timestamp, price] из
        формата CoinGecko в удобный для дальнейшего анализа формат.
        """
        raw_prices = [(1_700_000_000_000, 100.5), (1_700_003_600_000, 101.25)]
        fake_payload = make_market_chart_payload(raw_prices)

        def fake_get(url: str, params: dict, timeout: float) -> FakeResponse:
            return FakeResponse(status_code=200, payload=fake_payload)

        monkeypatch.setattr(requests, "get", fake_get)

        fetcher = CryptoDataFetcher()
        result = fetcher.fetch_history_30d("bitcoin")

        assert result == [
            {"timestamp": 1_700_000_000_000, "price": 100.5},
            {"timestamp": 1_700_003_600_000, "price": 101.25},
        ]
        # Дополнительно убеждаемся, что типы полей именно те, что описаны
        # в сигнатуре метода (int для timestamp, float для price), а не,
        # например, numpy.float64 или строки.
        assert isinstance(result[0]["timestamp"], int)
        assert isinstance(result[0]["price"], float)

    @pytest.mark.parametrize("bad_coin_id", ["", "   ", None, 123])
    def test_invalid_coin_id_raises_value_error_without_network_call(
        self, monkeypatch: pytest.MonkeyPatch, bad_coin_id
    ) -> None:
        """
        Шаг 1 (Arrange). Параметризуем тест четырьмя "плохими" значениями
        coin_id: пустая строка, строка из одних пробелов, None и число.
        Все они по заданию должны считаться некорректными.
        Шаг 2 (Arrange). Подменяем `requests.get` на функцию, которая
        бросает исключение при любом вызове. Если тест вдруг дойдёт до
        реального похода в сеть — мы сразу это заметим по упавшему тесту,
        а не потому что запрос "как-то" отработал.
        Шаг 3 (Act + Assert). Проверяем через `pytest.raises(ValueError)`,
        что метод бросает именно ValueError, причём делает это ДО того,
        как пытается сходить в сеть (это и подтверждает, что fake_get ни
        разу не был вызван — см. отдельную проверку ниже).
        """
        def fake_get_should_not_be_called(*args, **kwargs):
            raise AssertionError("Сетевой запрос не должен был выполняться для невалидного coin_id")

        monkeypatch.setattr(requests, "get", fake_get_should_not_be_called)

        fetcher = CryptoDataFetcher()
        with pytest.raises(ValueError):
            fetcher.fetch_history_30d(bad_coin_id)  # type: ignore[arg-type]

    def test_non_200_status_raises_value_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """
        Шаг 1 (Arrange). Эмулируем ситуацию, когда CoinGecko отвечает
        статусом 404 (например, монеты с таким id не существует).
        Шаг 2 (Act + Assert). Проверяем, что метод не пытается
        интерпретировать такой ответ как успешный, а сразу бросает
        ValueError — согласно явному требованию задания
        ("если API возвращает статус, отличный от 200 ... ValueError").
        """
        def fake_get(*args, **kwargs) -> FakeResponse:
            return FakeResponse(status_code=404, payload={})

        monkeypatch.setattr(requests, "get", fake_get)

        fetcher = CryptoDataFetcher()
        with pytest.raises(ValueError):
            fetcher.fetch_history_30d("not_a_real_coin")

    def test_rate_limit_429_is_retried_and_eventually_succeeds(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        Шаг 1 (Arrange). Симулируем типичную ситуацию с rate-limit
        CoinGecko: первые два запроса подряд возвращают 429 ("слишком
        много запросов"), а третий — успешный 200 с валидными данными.
        Мы считаем количество вызовов через простой счётчик-замыкание.
        Шаг 2 (Arrange). Подменяем `time.sleep` внутри модуля
        `crypto_dashboard` на пустышку, чтобы тест не ждал реальные
        секунды паузы между ретраями (мы проверяем ЛОГИКУ ретраев,
        а не реальные тайминги).
        Шаг 3 (Act). Вызываем `fetch_history_30d`.
        Шаг 4 (Assert). Убеждаемся, что:
          a) метод в итоге вернул корректно распарсенные данные
             (то есть не "сдался" после первого 429);
          b) `requests.get` был вызван ровно 3 раза — ни больше, ни
             меньше, что подтверждает работу цикла ретраев именно так,
             как задумано (до 3 попыток).
        """
        import crypto_dashboard as dashboard_module

        call_count = {"value": 0}
        success_payload = make_market_chart_payload([(1_700_000_000_000, 42.0)])

        def fake_get(*args, **kwargs) -> FakeResponse:
            call_count["value"] += 1
            if call_count["value"] < 3:
                return FakeResponse(status_code=429, payload={})
            return FakeResponse(status_code=200, payload=success_payload)

        monkeypatch.setattr(requests, "get", fake_get)
        monkeypatch.setattr(dashboard_module.time, "sleep", lambda seconds: None)

        fetcher = CryptoDataFetcher()
        result = fetcher.fetch_history_30d("bitcoin")

        assert result == [{"timestamp": 1_700_000_000_000, "price": 42.0}]
        assert call_count["value"] == 3

    def test_rate_limit_429_exhausted_raises_value_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        Шаг 1 (Arrange). Симулируем "плохой день" CoinGecko: ВСЕ попытки
        (все 3) возвращают 429. По логике метода это должно закончиться
        не бесконечным ожиданием, а явным ValueError после исчерпания
        попыток.
        Шаг 2 (Arrange). Как и в предыдущем тесте, "выключаем" реальное
        ожидание через monkeypatch `time.sleep`, чтобы тест был быстрым.
        Шаг 3 (Act + Assert). Проверяем, что после 3 неудачных попыток
        метод бросает ValueError, а не зависает и не возвращает
        частичные/пустые данные.
        Шаг 4 (Assert). Дополнительно проверяем количество вызовов
        `requests.get` — оно должно быть равно 3 (ровно столько попыток
        заложено в коде), а не 1 и не 10.
        """
        import crypto_dashboard as dashboard_module

        call_count = {"value": 0}

        def fake_get(*args, **kwargs) -> FakeResponse:
            call_count["value"] += 1
            return FakeResponse(status_code=429, payload={})

        monkeypatch.setattr(requests, "get", fake_get)
        monkeypatch.setattr(dashboard_module.time, "sleep", lambda seconds: None)

        fetcher = CryptoDataFetcher()
        with pytest.raises(ValueError):
            fetcher.fetch_history_30d("bitcoin")

        assert call_count["value"] == 3

    def test_network_exception_is_wrapped_into_value_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        Шаг 1 (Arrange). Эмулируем обрыв соединения / таймаут: сама
        библиотека `requests` в такой ситуации бросает
        `requests.RequestException` (или её подкласс, например
        `ConnectionError`, `Timeout`). Наша функция-заглушка имитирует
        именно такое поведение.
        Шаг 2 (Act + Assert). Проверяем, что метод не даёт "сырому"
        сетевому исключению вылететь наружу, а перехватывает его и
        оборачивает в понятный вызывающему коду `ValueError` — это важно,
        чтобы Streamlit-интерфейс (класс CryptoDashboard) мог единообразно
        обрабатывать все ошибки загрузки данных через один except ValueError.
        """
        def fake_get(*args, **kwargs):
            raise requests.exceptions.ConnectionError("имитация обрыва соединения")

        monkeypatch.setattr(requests, "get", fake_get)

        fetcher = CryptoDataFetcher()
        with pytest.raises(ValueError):
            fetcher.fetch_history_30d("bitcoin")

    def test_empty_prices_payload_raises_value_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """
        Шаг 1 (Arrange). Эмулируем "технически успешный", но бесполезный
        ответ: статус 200, но список "prices" в payload пустой (такое
        реально бывает, если у CoinGecko временные проблемы с данными по
        конкретной монете).
        Шаг 2 (Act + Assert). Проверяем, что метод не возвращает пустой
        список молча (это привело бы к падению дальше, при расчёте
        метрик в CryptoAnalytics, с непонятной ошибкой), а сразу явно
        сообщает о проблеме через ValueError.
        """
        def fake_get(*args, **kwargs) -> FakeResponse:
            return FakeResponse(status_code=200, payload={"prices": []})

        monkeypatch.setattr(requests, "get", fake_get)

        fetcher = CryptoDataFetcher()
        with pytest.raises(ValueError):
            fetcher.fetch_history_30d("bitcoin")


# ======================================================================
# ТЕСТЫ: CryptoAnalytics
# ======================================================================


class TestCryptoAnalytics:
    """
    Проверяем математику: волатильность, максимальную просадку, ROI и
    линейный прогноз. Для каждого теста заранее вручную посчитан
    ожидаемый результат — это и есть "эталон", с которым сравнивается
    то, что вернул код.
    """

    def test_constructor_raises_on_empty_data(self) -> None:
        """
        Шаг 1 (Act + Assert). Пустой список данных не может быть
        проанализирован (нет ни одной цены, чтобы посчитать метрики или
        построить тренд), поэтому конструктор должен явно бросать
        ValueError, а не создавать "битый" объект, который упадёт
        позже с непонятной ошибкой где-то в середине расчётов.
        """
        with pytest.raises(ValueError):
            CryptoAnalytics([])

    def test_metrics_on_hand_calculated_dataset(self) -> None:
        """
        Идея теста: берём небольшой ряд цен, для которого КАЖДУЮ метрику
        легко посчитать вручную на бумаге, и сравниваем с тем, что
        вычислил код.

        Ряд цен: [100, 120, 90, 95, 130, 80]

        Шаг 1. Волатильность — это просто std(prices) (population std,
        как считает numpy по умолчанию, ddof=0). Мы не подбираем "магическое"
        число руками, а перепроверяем тем же алгоритмом (np.std), но на
        отдельном, независимо созданном массиве — это всё ещё честная
        проверка, потому что тестирует, что CryptoAnalytics использует
        именно price-ряд, переданный в конструктор, без искажений
        (например, без случайного отбрасывания последней точки).

        Шаг 2. Максимальная просадка считается так:
            running_max = [100, 120, 120, 120, 130, 130]  (кумулятивный максимум)
            drawdown_i  = (price_i - running_max_i) / running_max_i
            drawdowns   = [0, 0, -0.25, -0.2083..., 0, -0.3846...]
            max_drawdown (в %) = min(drawdowns) * 100 = -38.46...%
        Худшая точка ряда — цена 80 после локального пика 130.

        Шаг 3. ROI считается как (последняя цена - первая цена) / первая
        цена * 100 = (80 - 100) / 100 * 100 = -20.0%.

        Шаг 4 (Assert). Сравниваем все три значения с ожидаемыми, используя
        `pytest.approx`, чтобы не спотыкаться об погрешности плавающей
        точки (float).
        """
        prices = [100.0, 120.0, 90.0, 95.0, 130.0, 80.0]
        data = [{"timestamp": i, "price": p} for i, p in enumerate(prices)]

        analytics = CryptoAnalytics(data)
        metrics = analytics.calculate_metrics()

        expected_volatility = float(np.std(np.array(prices)))
        expected_max_drawdown = -38.46153846153846  # см. расчёт в docstring выше
        expected_roi = -20.0

        assert metrics["volatility"] == pytest.approx(expected_volatility)
        assert metrics["max_drawdown"] == pytest.approx(expected_max_drawdown, abs=1e-6)
        assert metrics["roi"] == pytest.approx(expected_roi, abs=1e-9)

    def test_metrics_on_constant_price_series_are_all_zero(self) -> None:
        """
        Граничный случай: цена вообще не менялась 30 дней подряд
        (например, [50, 50, 50, 50, 50]).
        Шаг 1 (Assert). Волатильность (стандартное отклонение) у
        константного ряда математически всегда равна 0.
        Шаг 2 (Assert). Максимальная просадка тоже 0% — цена никогда не
        опускалась ниже своего "пика", потому что пик всегда равен
        текущей цене.
        Шаг 3 (Assert). ROI тоже 0% — актив не принёс ни прибыли, ни
        убытка.
        Этот тест защищает от ошибок деления на ноль/NaN в формулах,
        которые используют текущий и максимальный пик (running_max).
        """
        prices = [50.0] * 10
        data = [{"timestamp": i, "price": p} for i, p in enumerate(prices)]

        analytics = CryptoAnalytics(data)
        metrics = analytics.calculate_metrics()

        assert metrics["volatility"] == pytest.approx(0.0)
        assert metrics["max_drawdown"] == pytest.approx(0.0)
        assert metrics["roi"] == pytest.approx(0.0)

    def test_forecast_length_matches_requested_days(self) -> None:
        """
        Шаг 1 (Arrange). Берём произвольный (не обязательно линейный)
        ряд цен длиной 30 точек — как раз то количество, которое реально
        будет приходить из fetch_history_30d.
        Шаг 2 (Act). Запрашиваем прогноз на 5 дней (значение по умолчанию)
        и отдельно на 10 дней.
        Шаг 3 (Assert). Длина списка прогноза должна ТОЧНО совпадать с
        запрошенным количеством дней — ни на день больше, ни меньше.
        Это защищает от классической ошибки "на единицу" (off-by-one)
        в срезах/диапазонах индексов.
        """
        rng = np.random.default_rng(seed=42)
        prices = list(100 + rng.normal(scale=2.0, size=30).cumsum())
        data = [{"timestamp": i, "price": p} for i, p in enumerate(prices)]
        analytics = CryptoAnalytics(data)

        assert len(analytics.generate_forecast(days=5)) == 5
        assert len(analytics.generate_forecast(days=10)) == 10

    def test_forecast_on_perfectly_linear_data_continues_the_same_line(self) -> None:
        """
        Идея теста: если исходные данные УЖЕ являются идеальной прямой
        линией вида price(x) = slope * x + intercept, то линейная
        регрессия (МНК) обязана восстановить именно эту прямую без
        всякой погрешности — а значит, прогноз на будущее тоже обязан
        лечь ровно на эту же прямую.

        Шаг 1 (Arrange). Строим 30 точек по формуле price = 100 + 3 * x,
        где x = 0..29 (slope=3, intercept=100).
        Шаг 2 (Act). Запрашиваем прогноз на 5 дней вперёд (x = 30..34).
        Шаг 3 (Assert). Ожидаемые значения прогноза считаем ТОЙ ЖЕ
        формулой: 100 + 3 * x для x в 30..34, и сравниваем поточечно.
        Если бы в коде была ошибка (например, использовалась не та ось x,
        или прогноз "стартовал" не с той точки), этот тест сразу бы
        показал расхождение, потому что для идеальной прямой допуск на
        погрешность может быть очень маленьким.
        """
        slope, intercept = 3.0, 100.0
        prices = [intercept + slope * x for x in range(30)]
        data = [{"timestamp": i, "price": p} for i, p in enumerate(prices)]
        analytics = CryptoAnalytics(data)

        forecast = analytics.generate_forecast(days=5)

        expected = [intercept + slope * x for x in range(30, 35)]
        for actual_value, expected_value in zip(forecast, expected):
            assert actual_value == pytest.approx(expected_value, abs=1e-6)

    @pytest.mark.parametrize("bad_days", [0, -1, -10])
    def test_forecast_raises_on_non_positive_days(self, bad_days: int) -> None:
        """
        Шаг 1 (Arrange). Прогноз на "0 дней" или "отрицательное количество
        дней" не имеет физического смысла (что значит "прогноз на -3 дня"?).
        Шаг 2 (Act + Assert). Убеждаемся, что метод явно защищается от
        такого некорректного входа через ValueError, а не молча
        возвращает пустой список или список с отрицательной длиной
        (что вообще невозможно и привело бы к путанице у вызывающего кода).
        """
        data = [{"timestamp": i, "price": 100.0 + i} for i in range(10)]
        analytics = CryptoAnalytics(data)

        with pytest.raises(ValueError):
            analytics.generate_forecast(days=bad_days)


# ======================================================================
# ТЕСТЫ: CryptoDashboard (только чистая логика, без реального Streamlit-рендера)
# ======================================================================


class TestCryptoDashboardHelpers:
    """
    `CryptoDashboard.run()` — это "дирижёр", который вызывает Streamlit
    виджеты (селекторы, сайдбар, метрики) и поэтому по-настоящему
    тестируется только в реальном Streamlit-окружении (см. класс
    `TestCryptoDashboardSmoke` ниже). А вот приватные методы `_sma`,
    `_plot_history_with_sma` и `_plot_forecast` — это чистые функции без
    побочных эффектов, и их можно и нужно тестировать напрямую.
    """

    def test_sma_has_nan_prefix_of_expected_length(self) -> None:
        """
        Шаг 1 (Arrange). Скользящее среднее с окном 7 физически не может
        быть посчитано для первых 6 точек ряда (не хватает истории) —
        поэтому по контракту эти позиции должны быть NaN.
        Шаг 2 (Act). Считаем SMA-7 для массива из 10 последовательных
        чисел [1, 2, ..., 10].
        Шаг 3 (Assert). Проверяем, что позиции 0..5 (первые 6) — это NaN.
        """
        prices = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
        sma = CryptoDashboard._sma(prices, window=7)

        assert all(math.isnan(value) for value in sma[:6])

    def test_sma_values_match_manual_rolling_mean(self) -> None:
        """
        Шаг 1 (Arrange). Тот же массив [1..10], окно 7.
        Шаг 2 (Act). Считаем SMA-7.
        Шаг 3 (Assert). Проверяем каждое ожидаемое значение вручную:
          sma[6] = mean(1,2,3,4,5,6,7) = 4.0
          sma[7] = mean(2,3,4,5,6,7,8) = 5.0
          sma[8] = mean(3,4,5,6,7,8,9) = 6.0
          sma[9] = mean(4,5,6,7,8,9,10) = 7.0
        Это стандартная формула скользящего среднего: окно "едет" вправо
        на 1 позицию, каждый раз усредняя ровно 7 последних значений.
        """
        prices = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
        sma = CryptoDashboard._sma(prices, window=7)

        assert sma[6] == pytest.approx(4.0)
        assert sma[7] == pytest.approx(5.0)
        assert sma[8] == pytest.approx(6.0)
        assert sma[9] == pytest.approx(7.0)

    def test_plot_history_with_sma_contains_two_named_traces(self) -> None:
        """
        Шаг 1 (Arrange). Готовим 10 временных меток (по одному дню) и
        соответствующие им 10 цен.
        Шаг 2 (Act). Строим Figure через `_plot_history_with_sma`.
        Шаг 3 (Assert). На графике "История + SMA" по заданию должно быть
        РОВНО два ряда данных: сама цена и линия SMA-7. Проверяем и
        количество трасс (traces), и что среди их названий (name) есть
        и "Цена", и "SMA-7" — это гарантирует, что легенда графика будет
        понятной пользователю, а не просто "Series 1 / Series 2".
        """
        dashboard = CryptoDashboard()
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        timestamps = [start + timedelta(days=i) for i in range(10)]
        prices = np.array([100 + i for i in range(10)], dtype=float)

        fig = dashboard._plot_history_with_sma(timestamps, prices)

        # У настоящего plotly.graph_objects.Figure все добавленные трассы
        # хранятся в атрибуте `.data` (кортеж объектов go.Scatter и т.п.),
        # а не в несуществующем `.traces`. У каждой трассы имя доступно
        # напрямую через `.name` (а не через словарь `.kwargs`).
        assert len(fig.data) == 2
        trace_names = {trace.name for trace in fig.data}
        assert "Цена" in trace_names
        assert "SMA-7" in trace_names

    def test_plot_forecast_bridges_history_and_forecast_without_gap(self) -> None:
        """
        Шаг 1 (Arrange). Готовим короткую историю (5 дней) и прогноз на
        3 дня вперёд.
        Шаг 2 (Act). Строим Figure через `_plot_forecast`.
        Шаг 3 (Assert, часть 1). Убеждаемся, что на графике две трассы:
        "История" и трасса с прогнозом (имя которой содержит "Прогноз").
        Шаг 4 (Assert, часть 2) — самое важное: линия прогноза должна
        НАЧИНАТЬСЯ с последней исторической точки (чтобы на графике не
        было визуального разрыва между историей и прогнозом). Проверяем,
        что первая x-координата трассы прогноза равна последней дате
        истории, а первая y-координата равна последней исторической цене.
        """
        dashboard = CryptoDashboard()
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        timestamps = [start + timedelta(days=i) for i in range(5)]
        prices = np.array([100.0, 101.0, 102.0, 103.0, 104.0])
        forecast = [105.0, 106.0, 107.0]

        fig = dashboard._plot_forecast(timestamps, prices, forecast, forecast_days=3)

        # Как и в предыдущем тесте: реальные трассы лежат в `.data`, а имя
        # и координаты каждой трассы — это её собственные атрибуты
        # (`.name`, `.x`, `.y`), а не элементы словаря `.kwargs`.
        assert len(fig.data) == 2
        forecast_trace = next(trace for trace in fig.data if "Прогноз" in (trace.name or ""))

        # Первая точка "мостика" должна совпадать с последней точкой истории —
        # это и есть то самое "сшивание" истории и прогноза без разрыва линии.
        assert forecast_trace.x[0] == timestamps[-1]
        assert forecast_trace.y[0] == pytest.approx(prices[-1])
        # А дальше должны идти ровно значения прогноза, один в один.
        assert list(forecast_trace.y[1:]) == pytest.approx(forecast)


# ======================================================================
# ОПЦИОНАЛЬНЫЙ SMOKE-ТЕСТ ВСЕГО ПРИЛОЖЕНИЯ ЦЕЛИКОМ (через AppTest)
# ======================================================================


class TestCryptoDashboardSmoke:
    """
    Это "smoke"-тест (дымовой тест): он не проверяет каждую мелочь, а
    просто убеждается, что всё приложение целиком запускается без
    исключений и на странице реально появляются метрики и график —
    то есть что три класса корректно "склеены" друг с другом.

    Используется официальный фреймворк тестирования Streamlit
    (`streamlit.testing.v1.AppTest`, доступен начиная со Streamlit 1.28).
    Если он недоступен в окружении — тест аккуратно пропускается
    (`pytest.importorskip`), а не падает и не "красит" весь прогон в
    красный цвет из-за отсутствия опциональной возможности библиотеки.
    """

    def test_app_runs_end_to_end_without_exceptions(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """
        Шаг 1 (Arrange). Импортируем `AppTest`; если модуля нет —
        пропускаем тест (importorskip), чтобы не блокировать остальной
        набор тестов на старых версиях Streamlit.
        Шаг 2 (Arrange). Подменяем `requests.get` глобально (так же, как
        в тестах CryptoDataFetcher) — при прогоне всего приложения
        `AppTest` заново импортирует `crypto_dashboard.py`, но ссылка на
        библиотеку `requests` в Python одна на процесс, поэтому подмена
        сработает и внутри "свежего" импорта.
        Шаг 3 (Act). Запускаем приложение через `AppTest.from_file(...)`
        и вызываем `.run()` — это симулирует открытие страницы
        пользователем в браузере со значениями виджетов "по умолчанию".
        Шаг 4 (Assert). Проверяем:
          a) что при прогоне не возникло ни одного исключения
             (`app.exception` пусто) — это главная гарантия того, что
             три класса действительно работают вместе, а не только
             по отдельности;
          b) что на странице отрисовалось ровно 3 карточки метрик
             (волатильность, просадка, ROI), как того требует задание;
          c) что на странице есть хотя бы один Plotly-график.
        """
        streamlit_testing = pytest.importorskip(
            "streamlit.testing.v1",
            reason="Нужен Streamlit >= 1.28 с модулем тестирования AppTest",
        )
        AppTest = streamlit_testing.AppTest

        fake_payload = make_market_chart_payload(
            [(1_700_000_000_000 + i * 86_400_000, 100.0 + i) for i in range(30)]
        )

        def fake_get(*args, **kwargs) -> FakeResponse:
            return FakeResponse(status_code=200, payload=fake_payload)

        monkeypatch.setattr(requests, "get", fake_get)

        app = AppTest.from_file("crypto_dashboard.py")
        app.run()

        assert not app.exception, f"Приложение упало с исключением: {app.exception}"
        assert len(app.metric) == 3
        assert len(app.get("plotly_chart")) >= 1


# ======================================================================
# Мелкая, но полезная проверка констант модуля
# ======================================================================


def test_supported_coins_match_task_requirements() -> None:
    """
    Шаг 1 (Assert). Задание явно требует три конкретные монеты в
    выпадающем списке: bitcoin, ethereum, solana — ни больше, ни меньше,
    и именно в нижнем регистре (как ожидает CoinGecko API в качестве id).
    Этот тест защищает от случайной опечатки или "тихого" добавления/
    удаления монеты при будущих правках кода.
    """
    assert SUPPORTED_COINS == ("bitcoin", "ethereum", "solana")