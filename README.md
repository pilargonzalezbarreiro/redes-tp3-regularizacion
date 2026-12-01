# TP 3: Regularización del MLP sobre 20 Newsgroups

Extensión del TP de MLP sobre 20 Newsgroups: se agregan como hiperparámetros la penalización L1, L2 y L1+L2, Dropout (en la entrada y en las capas ocultas) y BatchNormalization, y se analiza su efecto sobre los pesos, los tiempos de entrenamiento, el learning rate y el ruido de las curvas.

## Archivos

- `TP3_Regularizacion_MLP_TNG.ipynb`: notebook ejecutada con todas las salidas y el análisis.
- `requirements.txt`: versiones con las que se corrió.
- `runs_mlflow_tensorboard.zip`: `mlflow.db` con todos los runs (un experimento de MLflow por sección) y `runs/` con TensorBoard del modelo final. No incluye los pesos del modelo.

## Cómo reproducir

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook TP3_Regularizacion_MLP_TNG.ipynb
```

Para mirar los runs, descomprimir el zip en la misma carpeta y correr:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
tensorboard --logdir runs
```

`MODO_RAPIDO = True` (en la celda de imports) corre todo con épocas y semillas reducidas en unos minutos, solo para comprobar que funciona.

## Entorno de la corrida entregada

- CPU de 2 núcleos, sin GPU, Python 3.13.
- Tiempo total: 83 minutos (búsqueda de Optuna 28 min, experimentos controlados 33 min).
- La celda "¿Qué pesos se lleva la penalización?" de la sección 4 se agregó después de la corrida principal y se ejecutó aparte con el mismo código y las mismas semillas (3 minutos). La red base de esa celda reproduce la semilla 0 de la tabla de experimentos controlados.

## Resultados principales

| Modelo | Accuracy test | F1 macro test | Loss test |
|---|---|---|---|
| TP 2 (MLP 1x128 tanh, sin regularizar, 20 épocas) | 0.6638 ± 0.0009 | 0.6568 ± 0.0007 | 1.553 |
| TP 3 (MLP 1x256 ReLU, dropout 0.6, 8 épocas) | 0.6825 ± 0.0019 | 0.6731 ± 0.0026 | 1.113 |

Media y desvío sobre 3 semillas, los dos modelos reentrenados en la misma máquina.
