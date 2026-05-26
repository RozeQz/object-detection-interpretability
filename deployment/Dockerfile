# =============================================================================
# Dockerfile для программной системы визуализации XAI для детекторов объектов.
#
# Реализует требования из ТЗ:
#   * 4.3.13 - технология развёртывания программной системы;
#   * 5.5    - совместимость с 64-разрядными Linux-системами;
#   * 5.8    - сгенерировать установочную версию ПО.
#
# Используется multi-stage сборка:
#   * stage 1 (builder) - устанавливает зависимости в виртуальное окружение;
#   * stage 2 (runtime) - переносит готовое окружение в чистый образ.
# Это позволяет уменьшить итоговый размер образа за счёт исключения
# build-инструментов (gcc, dev-заголовков), которые нужны только при
# установке некоторых пакетов (psutil, opencv).
# =============================================================================

# -----------------------------------------------------------------------------
# Stage 1: builder
# -----------------------------------------------------------------------------
FROM python:3.11-slim AS builder

# Системные зависимости, необходимые для компиляции некоторых Python-пакетов.
# libgl1 и libglib2.0-0 нужны opencv-python даже в headless-варианте
# в отдельных дистрибутивах.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Создаём изолированное виртуальное окружение для зависимостей
ENV VENV_PATH=/opt/venv
RUN python -m venv $VENV_PATH
ENV PATH="$VENV_PATH/bin:$PATH"

# Сначала копируем только requirements.txt, чтобы при изменении кода не
# инвалидировать слой с зависимостями (Docker layer caching)
WORKDIR /app
COPY requirements.txt .

# Обновляем pip и ставим зависимости. Используем CPU-вариант torch для
# уменьшения размера образа; для GPU нужно собирать отдельный образ
# с torch+cu121 (см. README, раздел "Развёртывание").
RUN pip install --upgrade pip \
    && pip install --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        -r requirements.txt

# -----------------------------------------------------------------------------
# Stage 2: runtime
# -----------------------------------------------------------------------------
FROM python:3.11-slim AS runtime

# Только runtime-зависимости (без build-essential)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Копируем виртуальное окружение из builder-стадии
ENV VENV_PATH=/opt/venv
COPY --from=builder $VENV_PATH $VENV_PATH
ENV PATH="$VENV_PATH/bin:$PATH"

# Создаём непривилегированного пользователя.
# Запуск Streamlit от root-а нежелателен с точки зрения безопасности.
RUN useradd --create-home --shell /bin/bash app
WORKDIR /app

# Копируем код приложения
COPY --chown=app:app . /app

# Создаём каталог для кэша моделей Ultralytics, чтобы они сохранялись
# между перезапусками контейнера (если каталог смонтирован как volume)
RUN mkdir -p /home/app/.config/Ultralytics && chown -R app:app /home/app

USER app

# Streamlit конфигурация: слушаем все интерфейсы, чтобы порт пробрасывался
# наружу контейнера; отключаем телеметрию.
ENV STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

EXPOSE 8501

# HEALTHCHECK для оркестраторов (Kubernetes, docker-compose, swarm)
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

CMD ["streamlit", "run", "app.py"]
