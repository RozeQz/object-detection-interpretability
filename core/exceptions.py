"""
Иерархия специализированных исключений системы визуализации XAI.

Все пользовательские исключения наследуются от XAISystemError, что позволяет
в UI-слое отлавливать их единым блоком и формировать понятные сообщения для
пользователя, отделяя их от системных ошибок Python.
"""


class XAISystemError(Exception):
    """Базовое исключение для всех ошибок системы."""
    pass


# ----- Ошибки уровня модели/детектора -----

class DetectorError(XAISystemError):
    """Базовое исключение для ошибок слоя детекторов."""
    pass


class ModelLoadError(DetectorError):
    """Ошибка загрузки весов модели (повреждённый файл, неверный формат)."""
    pass


class UnsupportedArchitectureError(DetectorError):
    """Запрошенная архитектура не поддерживается системой."""
    pass


class InferenceError(DetectorError):
    """Ошибка во время прямого прохода нейронной сети."""
    pass


# ----- Ошибки уровня XAI -----

class ExplainerError(XAISystemError):
    """Базовое исключение для ошибок слоя интерпретации."""
    pass


class UnsupportedMethodError(ExplainerError):
    """Запрошенный метод интерпретации не поддерживается."""
    pass


class TargetLayerError(ExplainerError):
    """Некорректный целевой слой для извлечения активаций."""
    pass


class GenerationError(ExplainerError):
    """Ошибка во время генерации тепловой карты."""
    pass


class GenerationTimeoutError(ExplainerError):
    """Превышен лимит времени генерации интерпретации (см. ТЗ, п.5.1)."""
    pass


# ----- Ошибки уровня входных данных -----

class ValidationError(XAISystemError):
    """Базовое исключение для ошибок валидации входов."""
    pass


class InvalidImageError(ValidationError):
    """Изображение повреждено или имеет неподдерживаемый формат."""
    pass


class InvalidWeightsError(ValidationError):
    """Файл весов не соответствует выбранной архитектуре."""
    pass


class InvalidParameterError(ValidationError):
    """Некорректное значение параметра, заданного пользователем."""
    pass
