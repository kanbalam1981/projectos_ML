# projectos_ML — Laboratorio PdM de Gustavo Verastegui

Laboratorio de **mantenimiento predictivo con Machine Learning**: monitoreo de condición, detección de anomalías y estimación de vida útil (RUL) aplicados a planta industrial.

> Regla del laboratorio: los resultados de prototipos usan **datos sintéticos etiquetados** hasta validarse con datos reales. El veto CRÍTICO siempre va **fuera del modelo**.

## Firma técnica
- Vibración: ≥4.5 mm/s REVISAR · ≥7.1 mm/s CRÍTICO (veto)
- Temperatura de balero: ≥70 °C REVISAR · ≥85 °C CRÍTICO
- Desequilibrio de corriente: ≥5% REVISAR · ≥10% CRÍTICO
- Línea base provisional: 5 mediciones sanas por punto

## Proyectos
| Proyecto | Carpeta | Estado | Resultado |
|---|---|---|---|
| Regresión lineal simple | notebooks/01-fundamentos/09_regresion-lineal-simple.ipynb | Práctica | |
| Autoencoder reductores y rodamientos | notebooks/02-anomalias/autoencoder-reductores-rodamientos.ipynb | Prototipo sintético | |
| Ruta manual + umbrales | notebooks/04-proyectos-planta | En curso | |
| Anomalías (PCA + Isolation Forest) | notebooks/02-anomalias | En curso | |
| Autoencoder de motores | notebooks/02-anomalias | Prototipo sintético | |
| RUL con LSTM + Monte Carlo | notebooks/03-redes-rul | Prototipo sintético | |
| Sombra digital AAF / INT-01 | notebooks/04-proyectos-planta | Diseño | |

## Cómo correr
1. Abre el notebook en Google Colab.
2. Ejecuta la celda de arranque (monta Drive + clona este repo).
3. Datos pesados y privados viven en Drive, nunca en este repo.

## Contacto
- LinkedIn: (pega tu URL)
- Correo: (opcional)
