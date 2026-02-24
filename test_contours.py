"""
test_contours.py
----------------
Détecte les lignes verticales et horizontales du plateau de morpion
dans les images de "captures/".

Pipeline
  1. Niveaux de gris + GaussianBlur + Canny
  2. HoughLinesP -> filtre les segments quasi-verticaux et quasi-horizontaux
  3. Si >= 2 lignes verticales ET >= 2 lignes horizontales :
       dessin en bleu (V) et vert (H)
     Sinon : label "echec"

Usage
-----
    python test_contours.py
"""

import os
import glob
import cv2 as cv
import numpy as np

# ── Paramètres ────────────────────────────────────────────────────────────────

INPUT_DIR  = "captures"
OUTPUT_DIR = "captures_contours"

# Canny
CANNY_LOW    = 20
CANNY_HIGH   = 80
BLUR_K       = 5

# HoughLinesP
HOUGH_THRESHOLD = 80    # votes minimum
HOUGH_MIN_LEN   = 60    # longueur min d'un segment (px)
HOUGH_MAX_GAP   = 15    # gap max dans un segment (px)

# Filtrage V / H
ANGLE_TOL_DEG = 20      # tolérance autour de 0° (H) ou 90° (V)

# Rendu
LINE_COLOR_H = (0, 255,   0)   # vert  — horizontales
LINE_COLOR_V = (255,  0,   0)  # bleu  — verticales
LINE_THICK   = 2
LABEL_COLOR  = (0, 165, 255)   # orange


# ══════════════════════════════════════════════════════════════════════════════
#  Détection des lignes
# ══════════════════════════════════════════════════════════════════════════════

def detect_lines(frame):
    """
    Canny + HoughLinesP, puis tri V / H.

    Retourne (h_lines, v_lines) : listes de tableaux [x1, y1, x2, y2].
    """
    gray  = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    blur  = cv.GaussianBlur(gray, (BLUR_K, BLUR_K), 0)
    edges = cv.Canny(blur, CANNY_LOW, CANNY_HIGH)

    segs = cv.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=HOUGH_THRESHOLD,
        minLineLength=HOUGH_MIN_LEN,
        maxLineGap=HOUGH_MAX_GAP,
    )

    h_lines, v_lines = [], []
    tol = np.tan(np.radians(ANGLE_TOL_DEG))

    if segs is not None:
        for seg in segs:
            x1, y1, x2, y2 = seg[0]
            dx = abs(x2 - x1)
            dy = abs(y2 - y1)
            if dx == 0 and dy == 0:
                continue
            if dy < dx * tol:    # quasi-horizontale (pente faible)
                h_lines.append(seg[0])
            elif dx < dy * tol:  # quasi-verticale (pente forte)
                v_lines.append(seg[0])

    return h_lines, v_lines, edges


# ══════════════════════════════════════════════════════════════════════════════
#  Traitement d'une image
# ══════════════════════════════════════════════════════════════════════════════

def process_image(path, out_dir):
    frame = cv.imread(path)
    if frame is None:
        print(f"  [ERREUR] impossible de lire {path}")
        return False

    result = frame.copy()

    h_lines, v_lines, edges = detect_lines(frame)
    found = len(h_lines) >= 2 and len(v_lines) >= 2

    if found:
        for x1, y1, x2, y2 in h_lines:
            cv.line(result, (x1, y1), (x2, y2), LINE_COLOR_H, LINE_THICK)
        for x1, y1, x2, y2 in v_lines:
            cv.line(result, (x1, y1), (x2, y2), LINE_COLOR_V, LINE_THICK)
        label = f"OK : {len(h_lines)}H  {len(v_lines)}V"
    else:
        label = f"echec : {len(h_lines)}H  {len(v_lines)}V"

    cv.putText(result, label, (10, 28),
               cv.FONT_HERSHEY_SIMPLEX, 0.8, LABEL_COLOR, 2)

    cv.imwrite(os.path.join(out_dir, os.path.basename(path)), result)
    cv.imwrite(os.path.join(out_dir, "edge_" + os.path.basename(path)), edges)
    return found


# ══════════════════════════════════════════════════════════════════════════════
#  Point d'entrée
# ══════════════════════════════════════════════════════════════════════════════

def main():
    if not os.path.isdir(INPUT_DIR):
        print(f"Dossier '{INPUT_DIR}' introuvable.")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    patterns = [
        os.path.join(INPUT_DIR, "*.jpg"),
        os.path.join(INPUT_DIR, "*.jpeg"),
        os.path.join(INPUT_DIR, "*.png"),
    ]
    paths = sorted(p for pat in patterns for p in glob.glob(pat))

    if not paths:
        print(f"Aucune image trouvee dans '{INPUT_DIR}'.")
        return

    print(f"{len(paths)} image(s) trouvee(s) dans '{INPUT_DIR}'")
    print(f"Resultats => '{OUTPUT_DIR}'\n")

    n_ok = 0
    for i, path in enumerate(paths, 1):
        found = process_image(path, out_dir=OUTPUT_DIR)
        status = "OK" if found else "echec"
        if found:
            n_ok += 1
        print(f"  [{i:4d}/{len(paths)}]  {os.path.basename(path)}  --  {status}")

    print(f"\nTermine. {n_ok}/{len(paths)} images avec lignes detectees.")
    print(f"Images sauvegardees dans '{OUTPUT_DIR}/'")


if __name__ == "__main__":
    main()
