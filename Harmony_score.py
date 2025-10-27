import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.color import rgb2lab


# ==============================
# 1. PREPARACIÓN DE IMAGEN
# ==============================
def preparar_imagen(ruta_imagen, ancho=400, alto=400):
    img = cv2.imread(ruta_imagen)
    if img is None:
        raise ValueError("No se pudo cargar la imagen.")
    img = cv2.resize(img, (ancho, alto))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


# ==============================
# 2. SEGMENTACIÓN BÁSICA
# ==============================
def segmentar_imagen(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    brillo = hsv[:, :, 2]
    _, mask_componentes = cv2.threshold(brillo, 180, 255, cv2.THRESH_BINARY)
    mask_fondo = cv2.bitwise_not(mask_componentes)
    mask_textos = cv2.inRange(brillo, 60, 150)

    segmentos = {
        "fondo": cv2.bitwise_and(img, img, mask=mask_fondo),
        "textos": cv2.bitwise_and(img, img, mask=mask_textos),
        "componentes": cv2.bitwise_and(img, img, mask=mask_componentes)
    }
    return segmentos


# ==============================
# 3. MÉTRICAS DE ARMONÍA
# ==============================
def calcular_contraste(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return np.std(gray) / 128.0


def calcular_consistencia_paleta(img):
    # Conversión a LAB para análisis perceptual
    lab = rgb2lab(img)
    pix = lab.reshape(-1, 3)

    # Calcular centroide cromático
    centroide = np.mean(pix, axis=0)
    dist = np.mean(np.linalg.norm(pix - centroide, axis=1))
    escala = 50
    consistencia = 1 / (1 + np.exp((dist - escala * 0.8) / 10))
    # Normalizar a [0,1]
    consistencia = float(np.clip(consistencia, 0.0, 1.0))
    return consistencia


def calcular_relacion_matiz(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    hue = hsv[:, :, 0].flatten()
    dispersion = np.std(hue)
    return max(0, 1 - dispersion / 90)


def calcular_saturacion_luminosidad(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1].flatten() / 255.0
    val = hsv[:, :, 2].flatten() / 255.0
    equilibrio = 1 - abs(np.mean(sat) - np.mean(val))
    return max(0, min(1, equilibrio))


def calcular_jerarquia_visual(segmentos):
    brillo_comp = np.mean(cv2.cvtColor(
        segmentos["componentes"], cv2.COLOR_RGB2GRAY))
    brillo_fondo = np.mean(cv2.cvtColor(
        segmentos["fondo"], cv2.COLOR_RGB2GRAY))
    return min(1, max(0, (brillo_comp - brillo_fondo) / 128))


def calcular_metricas(segmentos):
    full_img = sum(segmentos.values())
    return {
        "contraste": calcular_contraste(full_img),
        "consistencia": calcular_consistencia_paleta(full_img),
        "relacionMatiz": calcular_relacion_matiz(full_img),
        "saturacionLuminosidad": calcular_saturacion_luminosidad(full_img),
        "jerarquia": calcular_jerarquia_visual(segmentos)
    }


# ==============================
# 4. CÁLCULO DEL CHS
# ==============================
def calcular_CHS(metricas, pesos):
    CHS = sum(metricas[k] * pesos[k] for k in metricas)
    return round(CHS * 100, 2)


# ==============================
# 5. VISUALIZACIÓN
# ==============================
def mostrar_grafico(metricas, CHS):
    nombres = list(metricas.keys())
    valores = [metricas[k] * 100 for k in nombres]

    plt.figure(figsize=(7, 4))
    plt.barh(nombres, valores, color="#8e44ad", alpha=0.8)
    plt.axvline(CHS, color="#f39c12", linestyle="--", label=f"CHS = {CHS}%")

    plt.xlabel("Valor (%)")
    plt.title("Color Harmony Metrics")
    plt.legend()
    plt.grid(alpha=0.3, linestyle=":")
    plt.tight_layout()
    plt.show()


# ==============================
# 6. EVALUACIÓN PRINCIPAL
# ==============================
def evaluar_imagen(ruta_imagen):
    pesos = {
        "contraste": 0.4,
        "consistencia": 0.2,
        "relacionMatiz": 0.2,
        "saturacionLuminosidad": 0.1,
        "jerarquia": 0.1
    }

    descripciones = {
        "contraste": "diferencia entre claros y oscuros",
        "consistencia": "coherencia general de la paleta",
        "relacionMatiz": "equilibrio entre tonos dominantes",
        "saturacionLuminosidad": "balance de intensidad y brillo",
        "jerarquia": "destacación de elementos de acción"
    }

    img = preparar_imagen(ruta_imagen)
    segmentos = segmentar_imagen(img)
    metricas = calcular_metricas(segmentos)
    CHS = calcular_CHS(metricas, pesos)

    if CHS < 40:
        interpretacion = "Baja armonía cromática — requiere ajustes importantes."
    elif CHS < 70:
        interpretacion = "Armonía media — equilibrio parcial, con oportunidades de mejora."
    else:
        interpretacion = "Alta armonía cromática — diseño visualmente coherente y equilibrado."

    print(f"\n🔹 Color Harmony Score (CHS): {CHS}%")
    print("─────────────────────────────────────────────\n")
    for k, v in metricas.items():
        print(f"{k:25s}: {v:.3f}  ({descripciones[k]})")

    print("\nInterpretación general:")
    print(f"   {interpretacion}\n")

    mostrar_grafico(metricas, CHS)

    return CHS, metricas, interpretacion


# ==============================
# 7. EJEMPLO DE USO
# ==============================
if __name__ == "__main__":
    ruta = "interfaz.png"  # Cambiá por tu imagen
    evaluar_imagen(ruta)
