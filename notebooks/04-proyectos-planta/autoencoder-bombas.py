"""
Autoencoder en PyTorch para BOMBAS CENTRÍFUGAS — Predicción de Fallas
====================================================================

Cómo funciona un autoencoder (en dos líneas):
  1. Se entrena SOLO con datos sanos. Aprende a comprimir cada ventana
     de vibración a un espacio latente pequeño (2 números) y a
     reconstruirla desde ahí.
  2. Cuando llega una ventana con falla, la reconstrucción sale mal y el
     error de reconstrucción sube. Anomalía = error por encima del umbral
     (percentil 95 del error en validación sana).

Qué cambia frente al autoencoder del motor (`autoencoder.py`):
  * La bomba tiene su propia firma: frecuencia de giro ~49 Hz (motor de
    2 polos a 50 Hz con deslizamiento, ~2 940 rpm), frecuencia de paso
    de álabe BPF = nº de álabes × giro (6 álabes → ~294 Hz, presente
    también en sano, pequeña) y cavitación (ruido de banda ancha en
    alta frecuencia).
  * Las fallas sintéticas son las de una bomba centrífuga: cavitación,
    desbalanceo, falla de rodamiento y anomalía de paso de álabe.
  * Las features son 7: RMS, kurtosis, factor de cresta y energía
    espectral en 1X, paso de álabe, rodamiento y alta frecuencia.

Uso (en tu equipo con PyTorch / CUDA):
    python autoencoder_bombas.py
    python autoencoder_bombas.py --epochs 200 --latente 2
    python autoencoder_bombas.py --csv-sano bomba_sana.csv --csv bomba_prueba.csv

Salida:
    results_bombas/autoencoder_bombas_model.pt
    results_bombas/autoencoder_bombas_resultados.csv
    results_bombas/grafica_autoencoder_bombas.png

Datos: sintéticos, como el prototipo del motor. NO son datos de planta.
Para datos reales, usa --csv-sano / --csv con un CSV de vibración
(tiempo, aceleracion) de Tractian o del colector, igual que en
`anomaly_detection.py`. Las 10 bombas centrífugas están en el programa
de 65 equipos; los umbrales absolutos de tu ruta (4,5/7,1 mm/s, 5/10 %,
70/85 °C) siguen teniendo veto sobre cualquier alerta del modelo.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Solo para el modo CSV con datos reales.
from anomaly_detection import cargar_ventanas_csv

# ---------------------------------------------------------------------------
# 1. Datos sintéticos de bomba centrífuga
# ---------------------------------------------------------------------------
# fs típica de un colector de vibración: 5 000 Hz.
# Giro: ~49 Hz (2 940 rpm). Álabes del impulsor: 6 -> BPF ~294 Hz.
# Falla de rodamiento simulada alrededor de 162 Hz + impulsos.

FS_DEFAULT = 5000
F_GIRO = 49.0
N_ALABES = 6
F_PASO_ALABE = N_ALABES * F_GIRO  # ~294 Hz
F_RODAMIENTO = 162.0

TIPOS_FALLA = ("cavitacion", "desbalanceo", "rodamiento", "paso_alabe")


def generar_ventana_bomba(fs: int, duracion: float,
                          tipo_falla: str | None,
                          rng: np.random.Generator) -> np.ndarray:
    """Una ventana de vibración (aceleración, g) de bomba: sana o con falla.

    tipo_falla: None (sana), "cavitacion", "desbalanceo", "rodamiento"
    o "paso_alabe".
    """
    t = np.arange(int(fs * duracion)) / fs
    senal = (
        0.8 * np.sin(2 * np.pi * F_GIRO * t)          # 1X giro
        + 0.25 * np.sin(2 * np.pi * 2 * F_GIRO * t)   # 2X giro
        + 0.15 * np.sin(2 * np.pi * F_PASO_ALABE * t)  # paso de álabe (normal, pequeño)
        + rng.normal(0, 0.15, size=t.shape)
    )
    if tipo_falla == "cavitacion":
        # Ruido de banda ancha + ráfagas: la firma clásica de cavitación.
        senal = senal + rng.normal(0, 0.6, size=t.shape)
        rafagas = np.zeros_like(t)
        idx = rng.choice(len(t), size=200, replace=False)
        rafagas[idx] = rng.normal(0, 1.5, size=200)
        senal = senal + rafagas
    elif tipo_falla == "desbalanceo":
        # La 1X crece: el impulsor gira descentrado.
        senal = senal + 1.6 * np.sin(2 * np.pi * F_GIRO * t)
    elif tipo_falla == "rodamiento":
        senal = senal + 0.9 * np.sin(2 * np.pi * F_RODAMIENTO * t)
        impulsos = np.zeros_like(t)
        impulsos[:: int(fs / F_RODAMIENTO)] = 1.2
        senal = senal + impulsos
        senal = senal + rng.normal(0, 0.25, size=t.shape)
    elif tipo_falla == "paso_alabe":
        # El paso de álabe crece (desgaste, holgura) + su 2º armónico.
        senal = senal + 0.45 * np.sin(2 * np.pi * F_PASO_ALABE * t)
        senal = senal + 0.2 * np.sin(2 * np.pi * 2 * F_PASO_ALABE * t)
    elif tipo_falla is not None:
        raise ValueError(f"Tipo de falla desconocido: {tipo_falla}")
    return senal


# ---------------------------------------------------------------------------
# 2. Features por ventana (tiempo + FFT)
# ---------------------------------------------------------------------------

def extraer_features_bomba(senal: np.ndarray, fs: int) -> dict:
    rms = float(np.sqrt(np.mean(senal ** 2)))
    kurt = float(stats.kurtosis(senal))
    cresta = float(np.max(np.abs(senal)) / rms) if rms else 0.0

    espectro = np.abs(np.fft.rfft(senal * np.hanning(len(senal))))
    freqs = np.fft.rfftfreq(len(senal), 1 / fs)

    def energia(f_min: float, f_max: float) -> float:
        m = (freqs >= f_min) & (freqs < f_max)
        return float(np.sum(espectro[m] ** 2))

    total = float(np.sum(espectro ** 2)) or 1.0
    return {
        "rms": rms,
        "kurtosis": kurt,
        "factor_cresta": cresta,
        "energia_1x": float(np.log10(energia(40, 60) / total + 1e-6)),
        "energia_paso_alabe": float(np.log10(energia(280, 310) / total + 1e-6)),
        "energia_rodamiento": float(np.log10(energia(150, 175) / total + 1e-6)),
        "energia_alta_frec": float(np.log10(energia(500, 2000) / total + 1e-6)),
    }


# ---------------------------------------------------------------------------
# 3. Autoencoder
# ---------------------------------------------------------------------------

class AutoencoderBomba(nn.Module):
    def __init__(self, n_features: int = 7, latente: int = 2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_features, 16), nn.ReLU(),
            nn.Linear(16, latente),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latente, 16), nn.ReLU(),
            nn.Linear(16, n_features),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def construir_dataset(fs: int, n: int, tipo_falla: str | None,
                      rng: np.random.Generator, etiqueta: str) -> pd.DataFrame:
    filas = [extraer_features_bomba(
        generar_ventana_bomba(fs, 1.0, tipo_falla, rng), fs)
        for _ in range(n)]
    df = pd.DataFrame(filas)
    df["etiqueta_real"] = etiqueta
    df["tipo_falla"] = tipo_falla or "sano"
    return df


def construir_dataset_mixto(fs: int, n: int,
                            rng: np.random.Generator) -> pd.DataFrame:
    """Ventanas con falla mezclando los 4 tipos de falla de bomba."""
    tipos = list(rng.choice(list(TIPOS_FALLA), size=n))
    filas, etiquetas, tipos_out = [], [], []
    for tipo in tipos:
        filas.append(extraer_features_bomba(
            generar_ventana_bomba(fs, 1.0, tipo, rng), fs))
        etiquetas.append("falla")
        tipos_out.append(tipo)
    df = pd.DataFrame(filas)
    df["etiqueta_real"] = etiquetas
    df["tipo_falla"] = tipos_out
    return df


def error_reconstruccion(modelo, x: torch.Tensor, device: torch.device) -> np.ndarray:
    modelo.eval()
    with torch.no_grad():
        recon = modelo(x.to(device))
        err = ((recon - x.to(device)) ** 2).mean(dim=1)
    return err.cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predicción de Fallas: Autoencoder PyTorch para bombas centrífugas")
    parser.add_argument("--fs", type=int, default=5000)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--latente", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--n-healthy", type=int, default=160, dest="n_healthy")
    parser.add_argument("--n-faulty", type=int, default=40, dest="n_faulty")
    parser.add_argument("--salida", type=str, default="results_bombas")
    parser.add_argument("--csv", type=str, default=None,
                        help="CSV de vibración a evaluar (tiempo, aceleracion).")
    parser.add_argument("--csv-sano", type=str, default=None,
                        help="CSV de vibración sana para entrenar. Si se pasa "
                             "junto con --csv, la base se entrena con este "
                             "archivo y se evalúa --csv.")
    parser.add_argument("--ventana", type=float, default=1.0,
                        help="Duración de cada ventana en segundos (modo CSV).")
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {device} | torch {torch.__version__}")

    rng = np.random.default_rng(42)
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)

    if args.csv_sano and args.csv:
        # Modo real: base sana de un archivo, evaluación de otro.
        ventanas_sanas, fs = cargar_ventanas_csv(args.csv_sano, args.fs, args.ventana)
        ventanas_prueba, fs_prueba = cargar_ventanas_csv(args.csv, args.fs, args.ventana)
        assert fs == fs_prueba, "Los dos CSV deben tener la misma frecuencia de muestreo."
        df_train = pd.DataFrame([extraer_features_bomba(v, fs) for v in ventanas_sanas])
        df_train["etiqueta_real"] = "sano"
        df_train["tipo_falla"] = "sano"
        df_val = df_train.iloc[: max(1, len(df_train) // 4)].copy()
        df_falla = pd.DataFrame([extraer_features_bomba(v, fs) for v in ventanas_prueba])
        df_falla["etiqueta_real"] = "prueba"
        df_falla["tipo_falla"] = "prueba"
    else:
        # Datos sintéticos: sanos para entrenar/validar, fallas mezcladas solo para probar.
        df_train = construir_dataset(args.fs, 120, None, rng, "sano")
        df_val = construir_dataset(args.fs, 40, None, rng, "sano")
        df_falla = construir_dataset_mixto(args.fs, args.n_faulty, rng)

    columnas = [c for c in df_train.columns if c not in ("etiqueta_real", "tipo_falla")]

    # Estandarización ajustada SOLO con sanos de entrenamiento.
    media = df_train[columnas].mean().to_numpy(dtype=float)
    desv = df_train[columnas].std(ddof=1).to_numpy(dtype=float).copy()
    desv[desv == 0] = 1.0

    def a_tensor(df: pd.DataFrame) -> torch.Tensor:
        x = (df[columnas].to_numpy() - media) / desv
        return torch.tensor(x, dtype=torch.float32)

    x_train = a_tensor(df_train)
    loader = DataLoader(TensorDataset(x_train), batch_size=32, shuffle=True)

    modelo = AutoencoderBomba(n_features=len(columnas), latente=args.latente).to(device)
    opt = torch.optim.Adam(modelo.parameters(), lr=args.lr)
    perdida = nn.MSELoss()

    for epoca in range(1, args.epochs + 1):
        modelo.train()
        total = 0.0
        for (xb,) in loader:
            xb = xb.to(device)
            opt.zero_grad()
            out = modelo(xb)
            loss = perdida(out, xb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        if epoca % 25 == 0 or epoca == 1:
            print(f"Época {epoca:3d}/{args.epochs}  pérdida={total / len(x_train):.4f}")

    # Umbral: percentil 95 del error en validación sana.
    err_val = error_reconstruccion(modelo, a_tensor(df_val), device)
    umbral = float(np.percentile(err_val, 95))
    print(f"\nUmbral (p95 validación sana): {umbral:.4f}")

    # Evaluación.
    df_test = pd.concat([df_val, df_falla], ignore_index=True)
    err_test = error_reconstruccion(modelo, a_tensor(df_test), device)
    resultado = df_test.copy()
    resultado["error_reconstruccion"] = err_test
    resultado["es_anomalia"] = err_test > umbral
    resultado.to_csv(salida / "autoencoder_bombas_resultados.csv", index=False)

    for etiqueta in ("sano", "falla", "prueba"):
        sub = resultado[resultado["etiqueta_real"] == etiqueta]
        if len(sub) == 0:
            continue
        print(f"{etiqueta:>6}: n={len(sub):3d}  "
              f"error medio={sub['error_reconstruccion'].mean():.4f}  "
              f"marcadas como anomalía={int(sub['es_anomalia'].sum())} "
              f"({100 * sub['es_anomalia'].mean():.0f}%)")

    print("\nDetección por tipo de falla:")
    for tipo in sorted(resultado["tipo_falla"].unique()):
        if tipo in ("sano", "prueba"):
            continue
        sub = resultado[resultado["tipo_falla"] == tipo]
        print(f"  {tipo:>12}: n={len(sub):3d}  detectadas="
              f"{int(sub['es_anomalia'].sum())} "
              f"({100 * sub['es_anomalia'].mean():.0f}%)  "
              f"error medio={sub['error_reconstruccion'].mean():.4f}")

    torch.save(
        {"state_dict": modelo.state_dict(), "media": media, "desv": desv,
         "columnas": columnas, "umbral": umbral, "latente": args.latente},
        salida / "autoencoder_bombas_model.pt",
    )
    print(f"\nModelo guardado en: {salida / 'autoencoder_bombas_model.pt'}")
    print(f"Resultados guardados en: {salida / 'autoencoder_bombas_resultados.csv'}")

    # Gráfica.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(err_test, marker="o", ms=3, lw=0.5, label="Error de reconstrucción")
    ax.axhline(umbral, color="red", ls="--", label=f"Umbral p95 = {umbral:.3f}")
    ax.axvline(len(df_val), color="gray", ls=":",
               label="Empiezan las ventanas con falla")
    ax.set_ylabel("Error de reconstrucción (MSE)")
    ax.set_xlabel("Ventana")
    ax.set_title("Autoencoder bomba centrífuga: error bajo en sano, alto en falla")
    ax.legend()
    fig.tight_layout()
    png_path = salida / "grafica_autoencoder_bombas.png"
    fig.savefig(png_path, dpi=150)
    print(f"Gráfica guardada en: {png_path}")


if __name__ == "__main__":
    main()
