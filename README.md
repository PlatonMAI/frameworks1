# Лабораторная работа: исследование моделей обнаружения и распознавания объектов

**Студент:** Лебедько Платон  
**Группа:** М8О-407Б-22

---

## Датасет

**Stanford Dogs Dataset** — 20 580 изображений, 120 пород собак.

- Источник: http://vision.stanford.edu/aditya86/ImageNetDogs/
- Прямая ссылка на архив: http://vision.stanford.edu/aditya86/ImageNetDogs/images.tar

Датасет не включён в репозиторий — скачайте его самостоятельно (см. ниже).

---

## Воспроизведение результатов

### 1. Клонировать репозиторий

```bash
git clone <url-репозитория>
cd <папка-репозитория>
```

### 2. Установить зависимости

Требуется Python 3.9+.

```bash
pip install ultralytics torch torchvision matplotlib seaborn scikit-learn jupyter
```

> На Apple Silicon (M1/M2/M3) PyTorch использует MPS-бэкенд автоматически.  
> На машинах с CUDA GPU — CUDA подхватывается автоматически.  
> CPU тоже работает, но обучение займёт значительно больше времени.

### 3. Скачать датасет

Скачайте архив `images.tar` и поместите его в папку с ноутбуком под именем `Stanford_Dogs_Dataset.tar`:

```bash
wget -O Stanford_Dogs_Dataset.tar \
  http://vision.stanford.edu/aditya86/ImageNetDogs/images.tar
```

### 4. Запустить ноутбук

```bash
jupyter notebook lab.ipynb
```

Затем: **Kernel → Restart & Run All**.

Ноутбук автоматически:
1. Распакует датасет
2. Сформирует разбиение train/val/test (70/15/15)
3. Обучит все модели (yolo11n, yolo11m, MiniResNet)
4. Выведет метрики и графики

> **Примерное время выполнения:** ~2–3 часа на Apple M3 Pro.  
> Повторный запуск пропускает уже обученные модели (чекпоинты сохраняются в `runs/`).

---

## Структура работы

| Раздел | Содержание |
|--------|-----------|
| Раздел 1 | Описание датасета, выбор и обоснование метрик |
| Раздел 2 | Бейзлайн: yolo11n-cls (CNN) и yolo11m-cls (attention) |
| Раздел 3 | Улучшение бейзлайна: аугментации, label smoothing, cosine LR |
| Раздел 4 | Кастомная реализация MiniResNet с нуля и её улучшение |

## Итоговые результаты

| Модель | Top-1 | Top-5 | F1-macro |
|--------|-------|-------|----------|
| yolo11n-cls baseline | 0.7697 | 0.9625 | 0.7629 |
| **yolo11m-cls baseline** | **0.8444** | **0.9816** | **0.8384** |
| yolo11n-cls improved | 0.7400 | 0.9447 | 0.7353 |
| yolo11m-cls improved | 0.7709 | 0.9587 | 0.7658 |
| MiniResNet baseline | 0.5559 | 0.8466 | 0.5442 |
| MiniResNet improved | 0.5691 | 0.8669 | 0.5553 |
