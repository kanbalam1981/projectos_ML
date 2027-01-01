# Arranque fijo de cada notebook en Colab

```python
from google.colab import drive
drive.mount('/content/drive')  # datos pesados y privados

!git clone https://github.com/TU_USUARIO/lab-pdm-gustavo.git
%cd lab-pdm-gustavo
```

Al terminar: guardar resultados en Drive y subir el notebook a GitHub **sin salidas**
(Archivo → Guardar una copia en GitHub).
