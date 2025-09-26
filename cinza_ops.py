import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt


# ---------- utilidades ----------
def load_gray(path):
    """Carrega e garante 8-bit grayscale (modo 'L')."""
    img = Image.open(path)
    if img.mode != "L":
        img = img.convert("L")
    return np.array(img, dtype=np.uint8)

def save_gray(arr, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8), mode="L").save(path)

def hist_counts(arr):
    return np.bincount(arr.ravel(), minlength=256)

def plot_hist(arr, title, outpath=None):
    counts = hist_counts(arr)
    plt.figure()
    plt.bar(np.arange(256), counts)   # não define cor/estilo
    plt.title(title)
    plt.xlabel("Nível (0–255)")
    plt.ylabel("Frequência")
    plt.tight_layout()
    if outpath:
        Path(outpath).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(outpath, dpi=120)
        plt.close()
    else:
        plt.show()

def negative(arr):
    return 255 - arr

def gamma(arr, g):
    """Correção gama: r = 255 * (q/255)^g"""
    x = arr.astype(np.float32) / 255.0
    y = np.power(x, g)
    return np.clip(np.round(y * 255.0), 0, 255).astype(np.uint8)

def equalize(arr):
    """Equalização de histograma (usando cdf mínima mascarada)."""
    counts = hist_counts(arr)
    cdf = counts.cumsum()
    # evita comprimir tudo para 0 quando há níveis vazios no início
    mask = counts > 0
    cdf_min = cdf[mask].min()
    eq = np.floor((cdf - cdf_min) / (cdf[-1] - cdf_min) * 255.0)
    eq = np.clip(eq, 0, 255).astype(np.uint8)
    return eq[arr]


# ---------- pipeline ----------
def main():
    ap = argparse.ArgumentParser(description="Histogramas, negativo, gammas e equalização")
    ap.add_argument("--image", "-i", required=True, help="Caminho da imagem (jpg/png/bmp/tiff)")
    ap.add_argument("--outdir", "-o", default="outputs_grayscale_ops", help="Pasta de saída")
    ap.add_argument("--show", action="store_true", help="Mostrar gráficos ao final")
    args = ap.parse_args()

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    # original (tons de cinza)
    gray = load_gray(args.image)
    save_gray(gray, out / "original.png")
    plot_hist(gray, "Histograma - Original", out / "hist_original.png")

    # negativo
    neg = negative(gray)
    save_gray(neg, out / "negative.png")
    plot_hist(neg, "Histograma - Negativo", out / "hist_negative.png")

    # gamma 0.5 (clareia) e gamma 2 (escurece)
    gam05 = gamma(gray, 0.5)
    save_gray(gam05, out / "gamma_0_5.png")
    plot_hist(gam05, "Histograma - Gamma 0.5", out / "hist_gamma_0_5.png")

    gam2 = gamma(gray, 2.0)
    save_gray(gam2, out / "gamma_2.png")
    plot_hist(gam2, "Histograma - Gamma 2", out / "hist_gamma_2.png")

    # equalização
    eq = equalize(gray)
    save_gray(eq, out / "equalized.png")
    plot_hist(eq, "Histograma - Equalizado", out / "hist_equalized.png")

    print(f"\nArquivos salvos em: {out.resolve()}")
    for f in [
        "original.png","hist_original.png",
        "negative.png","hist_negative.png",
        "gamma_0_5.png","hist_gamma_0_5.png",
        "gamma_2.png","hist_gamma_2.png",
        "equalized.png","hist_equalized.png",
    ]:
        print(" -", f)

    if args.show:
        # Abre as figuras dos histogramas já salvas
        plt.show()


if __name__ == "__main__":
    main()
