#!/usr/bin/env python3
"""
test_detection.py
=================
Banc de test pour la détection de mouvement du projet AR TicTacToe.

Deux classes principales
------------------------
  BoardImageGenerator
      Génère des frames "caméra" synthétiques à partir d'un état du plateau :
      déformation perspective + bruit + variations de luminosité + effet
      de lavage projecteur.

      Rendu de la frame de détection
      ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
      Le coup EN COURS est rendu sous forme d'une forme organique sombre
      (10-40 % de la case, couleurs entre noir et gris foncé avec bruit
      par-pixel) pour simuler un objet physique posé sur le tableau blanc.
      Les coups PRÉCÉDENTS restent sous forme de rectangles colorés pleins
      (comme la projection réelle).

  MoveDetector
      Implémente le pipeline complet de détection avec trois méthodes
      interchangeables d'extraction de premier plan :
        A — MOG2 (approche actuelle dans coreAR.py)
        B — Seuillage adaptatif sur la différence de frames
        C — Contraste sigmoïde sur la différence de frames

      Chaque étape est une fonction dédiée pour faciliter l'inspection.
      Toutes les images intermédiaires sont sauvegardées dans ./test_captures/.

Usage interactif
----------------
  python test_detection.py

  Le plateau s'affiche dans le terminal.  Vous tapez "ligne col" (ex: "1 2")
  pour jouer un coup.  Le programme affiche si chaque méthode l'a détecté
  correctement et sauvegarde les images de debug.
"""

import os
import time
from typing import Optional, Tuple

import cv2 as cv
import numpy as np

import constants as cst


# ══════════════════════════════════════════════════════════════════════════════
#  BoardImageGenerator
# ══════════════════════════════════════════════════════════════════════════════

class BoardImageGenerator:
    """
    Génère des frames caméra simulées depuis un état de plateau TicTacToe.

    Le plateau est rendu en board-space (BOARD_MAX_SIZE × BOARD_MAX_SIZE) puis
    déformé par une homographie fixe imitant une caméra légèrement inclinée.
    Des distorsions (luminosité, bruit, lavage projecteur) sont appliquées.

    Deux modes de rendu
    -------------------
    - new_piece=None        : rendu classique (tous les pions = rectangles colorés)
    - new_piece=(row, col)  : le pion désigné est rendu comme forme organique sombre
                              (simule un objet physique sur le tableau), les autres
                              restent des rectangles colorés.

    Attributs publics
    -----------------
    board       : np.ndarray (3×3, int) — état confirmé (0=vide, 1=Rouge, 2=Bleu)
    H_board2cam : homographie board-space → camera-space
    H_cam2board : homographie camera-space → board-space  (= C2R synthétique)
    """

    CAM_W = 1280
    CAM_H = 720

    def __init__(self):
        self.board = np.zeros((3, 3), dtype=int)
        self._build_warp()

    # ── Construction de la transformation perspective ─────────────────────────

    def _build_warp(self):
        """
        Définit un mapping perspective fixe board-space → camera-space.
        Modifiez dst pour plus ou moins de distorsion.
        """
        src = np.float32([
            list(cst.MARKER_B1_TL),   # (  0,   0)
            list(cst.MARKER_B1_TR),   # (500,   0)
            list(cst.MARKER_B1_BR),   # (500, 500)
            list(cst.MARKER_B1_BL),   # (  0, 500)
        ])
        dst = np.float32([
            [180,  80],   # TL
            [920,  60],   # TR
            [980, 620],   # BR
            [120, 640],   # BL
        ])
        self.H_board2cam = cv.getPerspectiveTransform(src, dst)
        self.H_cam2board = cv.getPerspectiveTransform(dst, src)

    # ── Rendu du plateau ──────────────────────────────────────────────────────

    def _render_board(
        self,
        new_piece: Optional[Tuple[int, int]] = None,
    ) -> np.ndarray:
        """
        Rendu en board-space.

        new_piece : (row, col) → ce pion est dessiné comme forme organique sombre
                                 (simule un objet physique posé sur le tableau)
                    None       → rendu classique (rectangles colorés pleins)

        Note : new_piece ne doit PAS encore être dans self.board lors de l'appel.
        """
        img = np.zeros(cst.BOARD_MAX_SIZE + (3,), dtype=np.uint8)
        img[:] = cst.GRAY

        ex, ey = cst.EDGE_SIZE
        bw, bh = cst.BOARD_MAX_SIZE
        img[ey:bh - ey, ex:bw - ex] = cst.WHITE

        # Pions confirmés (rectangles colorés pleins)
        for r in range(3):
            for c in range(3):
                x0 = ex + c * cst.SQUARE_SIZE
                y0 = ey + r * cst.SQUARE_SIZE
                x1, y1 = x0 + cst.SQUARE_SIZE, y0 + cst.SQUARE_SIZE
                if self.board[r, c] == 1:
                    cv.rectangle(img, (x0, y0), (x1, y1), cst.RED,  -1)
                elif self.board[r, c] == 2:
                    cv.rectangle(img, (x0, y0), (x1, y1), cst.BLUE, -1)

        # Coup en cours : forme organique sombre (avant confirmation)
        if new_piece is not None:
            self._render_organic_piece(img, new_piece[0], new_piece[1])

        # Grille
        for k in range(1, 3):
            cv.line(img,
                    (ex + k * cst.SQUARE_SIZE, ey),
                    (ex + k * cst.SQUARE_SIZE, bh - ey),
                    cst.BLACK, cst.LINE_SIZE)
            cv.line(img,
                    (ex, ey + k * cst.SQUARE_SIZE),
                    (bw - ex, ey + k * cst.SQUARE_SIZE),
                    cst.BLACK, cst.LINE_SIZE)
        return img

    def _render_organic_piece(
        self,
        img: np.ndarray,
        row: int,
        col: int,
    ):
        """
        Dessine une forme organique sombre dans la cellule (row, col).

        Caractéristiques
        ----------------
        - Aire : 10 – 40 % de la case (aléatoire)
        - Forme : polygone irrégulier (rayons perturbés autour d'un centre)
        - Couleur de base : noir à gris foncé (valeur BGR entre 5 et 65)
        - Texture : bruit Gaussien par-pixel ±20 niveaux, plafonné à 80

        Cela simule un objet physique sombre posé sur le tableau blanc :
        le projecteur éclaire partiellement l'objet (d'où il n'est pas
        purement noir), et la texture imite les variations de surface.
        """
        ex, ey = cst.EDGE_SIZE
        size   = cst.SQUARE_SIZE

        x0 = ex + col * size
        y0 = ey + row * size

        # ── Rayon cible pour 10-40 % de la case ──────────────────────────────
        area_frac  = np.random.uniform(0.10, 0.40)
        radius     = max(8, int(np.sqrt(area_frac * size * size / np.pi)))

        # ── Centre légèrement décalé (reste dans la case) ─────────────────────
        max_offset = max(1, radius // 4)
        cx = x0 + size // 2 + np.random.randint(-max_offset, max_offset + 1)
        cy = y0 + size // 2 + np.random.randint(-max_offset, max_offset + 1)

        # ── Polygone irrégulier ───────────────────────────────────────────────
        n_pts  = np.random.randint(7, 14)
        angles = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
        # Légère perturbation angulaire pour briser la symétrie
        angles += np.random.uniform(-np.pi / n_pts * 0.4,
                                     np.pi / n_pts * 0.4, n_pts)
        # Rayons variables : 60 – 140 % du rayon moyen
        radii  = radius * np.random.uniform(0.60, 1.40, n_pts)

        pts = np.array([
            [int(cx + r * np.cos(a)), int(cy + r * np.sin(a))]
            for r, a in zip(radii, angles)
        ], dtype=np.int32)

        # ── Couleur de base sombre (noir → gris foncé) ────────────────────────
        base   = int(np.random.uniform(5, 65))
        # Légère teinte aléatoire entre les canaux (reste très sombre)
        color  = tuple(int(np.clip(base + np.random.randint(-8, 9), 0, 80))
                       for _ in range(3))
        cv.fillPoly(img, [pts], color)

        # ── Texture par-pixel (bruit Gaussien, plafonné à 80) ─────────────────
        # Masque binaire de la forme
        mask = np.zeros(img.shape[:2], dtype=np.uint8)
        cv.fillPoly(mask, [pts], 255)

        # Bounding box avec marge
        pad   = 5
        y_lo  = max(0, cy - radius - pad)
        y_hi  = min(img.shape[0], cy + radius + pad)
        x_lo  = max(0, cx - radius - pad)
        x_hi  = min(img.shape[1], cx + radius + pad)

        roi       = img[y_lo:y_hi, x_lo:x_hi].astype(np.float32)
        roi_mask  = mask[y_lo:y_hi, x_lo:x_hi]
        noise     = np.random.normal(0.0, 20.0, roi.shape)
        roi_noisy = np.clip(roi + noise, 0, 80).astype(np.uint8)

        img[y_lo:y_hi, x_lo:x_hi] = np.where(
            roi_mask[:, :, np.newaxis] > 0,
            roi_noisy,
            img[y_lo:y_hi, x_lo:x_hi],
        )

    # ── Pipeline de distorsion ────────────────────────────────────────────────

    def board_to_camera(
        self,
        brightness: float = 1.0,
        contrast: float = 1.0,
        noise_std: float = 8.0,
        projector_wash: float = 0.0,
        new_piece: Optional[Tuple[int, int]] = None,
    ) -> np.ndarray:
        """
        Rend le plateau et produit une frame caméra simulée.

        Paramètres
        ----------
        brightness     : facteur multiplicatif de luminosité (0.5 = sombre, 1.5 = surexposé)
        contrast       : facteur de contraste centré sur 128
                           1.0 = neutre
                           > 1 = contraste élevé (blancs plus blancs, noirs plus noirs)
                           < 1 = contraste faible (tout converge vers le gris moyen)
        noise_std      : écart-type du bruit Gaussien capteur
        projector_wash : [0, 1] — lumière projetée qui lave les zones sombres
        new_piece      : (row, col) — si fourni, ce pion est rendu organique
                         (coup en cours) ; sinon rendu classique
        """
        board_img = self._render_board(new_piece=new_piece)

        cam = cv.warpPerspective(
            board_img, self.H_board2cam,
            (self.CAM_W, self.CAM_H),
            borderValue=tuple(int(x) for x in cst.GRAY),
        )

        # 1) Lavage projecteur : les zones sombres reçoivent de la lumière réfléchie
        if projector_wash > 0.0:
            cam_f = cam.astype(np.float32)
            cam = np.clip(cam_f + (255.0 - cam_f) * projector_wash, 0, 255).astype(np.uint8)

        # 2) Luminosité globale
        if brightness != 1.0:
            cam = np.clip(cam.astype(np.float32) * brightness, 0, 255).astype(np.uint8)

        # 3) Contraste centré sur 128 : output = (input - 128) * contrast + 128
        if contrast != 1.0:
            cam = np.clip((cam.astype(np.float32) - 128.0) * contrast + 128.0,
                          0, 255).astype(np.uint8)

        # 4) Bruit capteur Gaussien
        if noise_std > 0.0:
            noise = np.random.normal(0.0, noise_std, cam.shape)
            cam = np.clip(cam.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        return cam

    # ── Helpers ───────────────────────────────────────────────────────────────

    def place_piece(self, row: int, col: int, player: int = 1) -> bool:
        """Confirme un pion sur le plateau. Retourne False si la case est occupée."""
        if self.board[row, col] != 0:
            return False
        self.board[row, col] = player
        return True

    def reset(self):
        self.board[:] = 0

    def cell_center_camera(self, row: int, col: int) -> Tuple[int, int]:
        """Retourne le pixel (x, y) du centre de la cellule en espace caméra."""
        ex, ey = cst.EDGE_SIZE
        xb = ex + col * cst.SQUARE_SIZE + cst.SQUARE_SIZE // 2
        yb = ey + row * cst.SQUARE_SIZE + cst.SQUARE_SIZE // 2
        pt = np.array([[[xb, yb]]], dtype=np.float32)
        cam = cv.perspectiveTransform(pt, self.H_board2cam)
        return tuple(cam[0][0].astype(int))


# ══════════════════════════════════════════════════════════════════════════════
#  MoveDetector
# ══════════════════════════════════════════════════════════════════════════════

class MoveDetector:
    """
    Teste trois stratégies d'extraction de premier plan dans le même pipeline.

    Toutes partagent le pré-traitement (CLAHE LAB) et le post-traitement
    (morphologie → contours → projection C2R).  Seule l'étape 3 diffère :

      Méthode A — MOG2             : modèle de fond adaptatif (coreAR actuel)
      Méthode B — Adaptive thr.   : seuillage adaptatif sur la diff de frames
      Méthode C — Sigmoïde        : contraste sigmoïde sur la diff de frames

    Étapes individuelles exposées
    -----------------------------
      step_to_gray        (1) BGR → niveaux de gris
      step_clahe_lab      (2) CLAHE sur canal L (espace LAB) — fidèle à coreAR
      step_diff           (3a) Différence absolue avec la frame de référence
      step_mog2           (3b) Foreground MOG2
      step_adaptive_thr   (3c) Seuillage adaptatif sur la diff CLAHE
      step_sigmoid        (3d) Contraste sigmoïde sur la diff
      step_morphology     (4) Ouverture + Fermeture morphologiques
      step_find_contour   (5) Plus grand contour (filtre par aire)
      step_centroid       (6) Centroïde du contour
      step_to_board_space (7) C2R : espace caméra → espace plateau
    """

    _MIN_AREA = 200      # px² — aire minimale du contour
    _MORPH_KS = 7        # taille du noyau morphologique

    def __init__(self, C2R: np.ndarray, cam_size: Tuple[int, int] = (1280, 720)):
        self.C2R      = C2R
        self.cam_size = cam_size

        self._clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._mog2  = cv.createBackgroundSubtractorMOG2(
            history=200, varThreshold=16, detectShadows=False
        )
        self._kernel = cv.getStructuringElement(
            cv.MORPH_ELLIPSE, (self._MORPH_KS, self._MORPH_KS)
        )
        self._ref_frame: Optional[np.ndarray] = None

        # Mettre à False en mode automatisé pour ne pas écrire des milliers de fichiers
        self.save_steps: bool = True

        os.makedirs("test_captures", exist_ok=True)

    # ── Initialisation du fond ────────────────────────────────────────────────

    def set_background(self, ref_frame: np.ndarray, n_warmup: int = 50):
        """
        Mémorise ref_frame pour les méthodes B et C (diff),
        et réchauffe MOG2 avec n_warmup passages (méthode A).
        Recrée MOG2 pour garantir un état propre entre deux tests.
        """
        self._ref_frame = ref_frame.copy()
        # Réinitialisation complète : on recrée l'objet pour effacer l'historique
        self._mog2 = cv.createBackgroundSubtractorMOG2(
            history=200, varThreshold=16, detectShadows=False
        )
        for _ in range(n_warmup):
            self._mog2.apply(ref_frame)

    # ═════════════════════════════════════════════════════════════════════════
    #  Étapes individuelles du pipeline
    # ═════════════════════════════════════════════════════════════════════════

    def step_to_gray(self, frame: np.ndarray) -> np.ndarray:
        """BGR → niveaux de gris."""
        return cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

    def step_clahe_lab(self, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        CLAHE sur le canal L (LAB) — identique à coreAR.py.
        Normalise la luminosité sans modifier les teintes.
        Retourne (frame_normalisée_BGR, gray_normalisé).
        """
        lab          = cv.cvtColor(frame, cv.COLOR_BGR2LAB)
        l_ch, a, b  = cv.split(lab)
        l_eq         = self._clahe.apply(l_ch)
        normalized   = cv.cvtColor(cv.merge([l_eq, a, b]), cv.COLOR_LAB2BGR)
        gray         = cv.cvtColor(normalized, cv.COLOR_BGR2GRAY)
        return normalized, gray

    def step_diff(self, gray: np.ndarray) -> np.ndarray:
        """
        Différence absolue entre gray et la frame de référence.
        Résultat : valeurs proches de 0 = zone inchangée,
                   valeurs élevées   = zone modifiée.
        """
        if self._ref_frame is None:
            raise RuntimeError("Appelez set_background() avant step_diff().")
        ref_gray = cv.cvtColor(self._ref_frame, cv.COLOR_BGR2GRAY)
        return cv.absdiff(ref_gray, gray)

    def step_mog2(self, gray: np.ndarray) -> np.ndarray:
        """
        Soustraction de fond MOG2 (apprentissage figé, learningRate=0).
        Entrée : gray après CLAHE LAB.
        """
        return self._mog2.apply(gray, learningRate=0)

    def step_adaptive_thr(
        self,
        diff: np.ndarray,
        block_size: int = 11,
        C: int = 4,
    ) -> np.ndarray:
        """
        Seuillage adaptatif Gaussien sur la différence de frames.

        Seuil effectif par pixel = moyenne_locale + C  (zones bien au-dessus
        de la moyenne locale → détectées comme changement).

        Paramètres
        ----------
        block_size : taille du voisinage (entier impair ≥ 3)
        C          : décalage positif sur la moyenne locale
        """
        diff_eq = self._clahe.apply(diff)
        return cv.adaptiveThreshold(
            diff_eq, 255,
            cv.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv.THRESH_BINARY,
            block_size,
            -C,    # OpenCV : seuil = mean - (-C) = mean + C
        )

    def step_sigmoid(
        self,
        diff: np.ndarray,
        center: int = 25,
        steepness: float = 0.20,
        binary_thr: int = 160,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Amélioration sigmoïde de la différence de frames.

        s(x) = 1 / (1 + exp(-(x - center) * steepness))
          → valeurs < center  convergent vers 0   (fond)
          → valeurs > center  convergent vers 255 (changement)

        Paramètres
        ----------
        center     : valeur de diff correspondant au bruit (~niveau de bruit)
        steepness  : pente de la sigmoïde (plus élevé = transition plus nette)
        binary_thr : seuil binaire final après la sigmoïde

        Retourne
        --------
        (masque_binaire, image_sigmoïde_pour_visualisation)
        """
        d        = diff.astype(np.float32)
        enhanced = 1.0 / (1.0 + np.exp(-(d - center) * steepness))
        vis      = (enhanced * 255).astype(np.uint8)
        _, binary = cv.threshold(vis, binary_thr, 255, cv.THRESH_BINARY)
        return binary, vis

    def step_morphology(self, mask: np.ndarray) -> np.ndarray:
        """Ouverture (supprime bruit ponctuel) puis Fermeture (comble les trous)."""
        opened = cv.morphologyEx(mask, cv.MORPH_OPEN,  self._kernel)
        closed = cv.morphologyEx(opened, cv.MORPH_CLOSE, self._kernel)
        return closed

    def step_find_contour(self, mask: np.ndarray) -> Optional[np.ndarray]:
        """
        Retourne le plus grand contour externe, ou None si :
          - aucun contour trouvé
          - aire < _MIN_AREA px²
        """
        cnts, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        biggest = max(cnts, key=cv.contourArea)
        return biggest if cv.contourArea(biggest) >= self._MIN_AREA else None

    def step_centroid(self, contour: np.ndarray) -> Optional[np.ndarray]:
        """Centroïde [x, y] du contour, ou None si moments nuls."""
        M = cv.moments(contour)
        if M["m00"] == 0:
            return None
        return np.float32([[M["m10"] / M["m00"], M["m01"] / M["m00"]]])

    def step_to_board_space(self, cam_pt: np.ndarray) -> np.ndarray:
        """Convertit un point caméra [x, y] en coordonnées espace plateau via C2R."""
        pt = np.array([[[cam_pt[0, 0], cam_pt[0, 1]]]], dtype=np.float32)
        return cv.perspectiveTransform(pt, self.C2R)[0][0]

    # ═════════════════════════════════════════════════════════════════════════
    #  Pipelines complets
    # ═════════════════════════════════════════════════════════════════════════

    def detect_mog2(
        self, frame: np.ndarray, tag: str = "mog2"
    ) -> Tuple[Optional[np.ndarray], np.ndarray]:
        """
        Méthode A — Pipeline MOG2 (fidèle à coreAR.py).
        1→gray  2→CLAHE_LAB  3b→MOG2  4→morpho  5→contour  6→centroïde  7→C2R
        """
        _, gray  = self.step_clahe_lab(frame)
        mask_raw = self.step_mog2(gray)
        mask     = self.step_morphology(mask_raw)
        return self._finalise(frame, gray, mask_raw, mask, tag, "MOG2")

    def detect_adaptive(
        self, frame: np.ndarray, tag: str = "adaptive"
    ) -> Tuple[Optional[np.ndarray], np.ndarray]:
        """
        Méthode B — Seuillage adaptatif sur la différence de frames.
        1→gray  2→CLAHE_LAB  3a→diff  3c→adaptive_thr  4→morpho  5→contour  7→C2R
        """
        _, gray  = self.step_clahe_lab(frame)
        diff     = self.step_diff(gray)
        mask_raw = self.step_adaptive_thr(diff)
        mask     = self.step_morphology(mask_raw)
        return self._finalise(frame, diff, mask_raw, mask, tag, "Adaptive")

    def detect_sigmoid(
        self, frame: np.ndarray, tag: str = "sigmoid"
    ) -> Tuple[Optional[np.ndarray], np.ndarray]:
        """
        Méthode C — Contraste sigmoïde sur la différence de frames.
        1→gray  2→CLAHE_LAB  3a→diff  3d→sigmoid  4→morpho  5→contour  7→C2R
        """
        _, gray         = self.step_clahe_lab(frame)
        diff            = self.step_diff(gray)
        mask_raw, sig   = self.step_sigmoid(diff)
        mask            = self.step_morphology(mask_raw)
        return self._finalise(frame, sig, mask_raw, mask, tag, "Sigmoid")

    # ═════════════════════════════════════════════════════════════════════════
    #  Helpers internes
    # ═════════════════════════════════════════════════════════════════════════

    def _finalise(
        self,
        frame: np.ndarray,
        enhanced: np.ndarray,
        mask_raw: np.ndarray,
        mask: np.ndarray,
        tag: str,
        label: str,
    ) -> Tuple[Optional[np.ndarray], np.ndarray]:
        """Étapes finales : centroïde → C2R → dessin → sauvegarde."""
        contour   = self.step_find_contour(mask)
        board_pos = None
        result    = frame.copy()

        if contour is not None:
            cam_pt = self.step_centroid(contour)
            if cam_pt is not None:
                board_pos = self.step_to_board_space(cam_pt)
                cx, cy    = int(cam_pt[0, 0]), int(cam_pt[0, 1])
                cv.drawContours(result, [contour], -1, (0, 255, 0), 2)
                cv.circle(result, (cx, cy), 10, (0, 255, 0), -1)
                cv.putText(
                    result,
                    f"{label} ({board_pos[0]:.0f},{board_pos[1]:.0f})",
                    (cx + 12, cy - 8),
                    cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
                )

        self._draw_board_overlay(result)
        if self.save_steps:
            self._save_steps(tag, frame, enhanced, mask_raw, mask, result)
        return board_pos, result

    def _draw_board_overlay(self, frame: np.ndarray):
        """Superpose le contour du plateau (rouge) et la grille 3×3 (cyan)."""
        if self.C2R is None:
            return
        R2C = np.linalg.inv(self.C2R)
        ex, ey = cst.EDGE_SIZE
        sx = cst.BOARD_MAX_SIZE[0] - ex
        sy = cst.BOARD_MAX_SIZE[1] - ey

        board_pts = np.float32([
            [[0, 0]], [[cst.BOARD_MAX_SIZE[0], 0]],
            [[cst.BOARD_MAX_SIZE[0], cst.BOARD_MAX_SIZE[1]]], [[0, cst.BOARD_MAX_SIZE[1]]],
        ])
        cam_pts = cv.perspectiveTransform(board_pts, R2C).astype(np.int32)
        cv.polylines(frame, [cam_pts], True, (0, 0, 255), 2)

        for k in range(4):
            x_r = ex + k * cst.SQUARE_SIZE
            pts = np.float32([[[x_r, ey]], [[x_r, sy]]])
            cp  = cv.perspectiveTransform(pts, R2C).astype(np.int32)
            cv.line(frame, tuple(cp[0][0]), tuple(cp[1][0]), (255, 255, 0), 1)

            y_r = ey + k * cst.SQUARE_SIZE
            pts = np.float32([[[ex, y_r]], [[sx, y_r]]])
            cp  = cv.perspectiveTransform(pts, R2C).astype(np.int32)
            cv.line(frame, tuple(cp[0][0]), tuple(cp[1][0]), (255, 255, 0), 1)

    def _save_steps(
        self,
        tag: str,
        frame: np.ndarray,
        enhanced: np.ndarray,
        mask_raw: np.ndarray,
        mask: np.ndarray,
        result: np.ndarray,
    ):
        """Sauvegarde 5 images intermédiaires dans test_captures/."""
        ts = f"{time.time():.3f}"
        p  = f"test_captures/{tag}_{ts}"
        cv.imwrite(f"{p}_0_input.jpg",    frame)
        cv.imwrite(f"{p}_1_enhanced.jpg", enhanced)
        cv.imwrite(f"{p}_2_mask_raw.jpg", mask_raw)
        cv.imwrite(f"{p}_3_mask.jpg",     mask)
        cv.imwrite(f"{p}_4_result.jpg",   result)


# ══════════════════════════════════════════════════════════════════════════════
#  Fonctions utilitaires
# ══════════════════════════════════════════════════════════════════════════════

def board_pos_to_cell(pos: np.ndarray) -> Tuple[int, int]:
    """Convertit une position espace plateau (x, y) en indice (ligne, col) 0-2."""
    ex, ey = cst.EDGE_SIZE
    col = int((pos[0] - ex) / cst.SQUARE_SIZE)
    row = int((pos[1] - ey) / cst.SQUARE_SIZE)
    return row, col



# ══════════════════════════════════════════════════════════════════════════════
#  AutoTester
# ══════════════════════════════════════════════════════════════════════════════

class AutoTester:
    """
    Automatise N tests avec des paramètres de distorsion aléatoires.

    Pour chaque test
    ----------------
    1. État du plateau aléatoire (0-4 pions existants)
    2. Case cible aléatoire (vide)
    3. Paramètres de distorsion aléatoires dans leurs plages
    4. Frame de référence propre → set_background()
    5. Frame de détection avec forme organique sombre
    6. Exécution des 3 pipelines → enregistrement succès/échec

    Après les N tests
    -----------------
    - Résumé textuel (précision globale par méthode)
    - Graphique matplotlib :
        · 4 sous-graphes (un par paramètre) : précision (%) vs valeur du paramètre
        · 1 sous-graphe récapitulatif : précision globale par méthode (barres)
    """

    METHODS = ["MOG2", "Adaptive", "Sigmoid"]
    COLORS  = {"MOG2": "#1976D2", "Adaptive": "#388E3C", "Sigmoid": "#F57C00"}

    PARAM_RANGES = {
        "brightness":     (0.5, 1.5),
        "contrast":       (0.5, 2.0),
        "noise_std":      (0.0, 30.0),
        "projector_wash": (0.0, 0.45),
    }
    PARAM_LABELS = {
        "brightness":     "Luminosité",
        "contrast":       "Contraste",
        "noise_std":      "Bruit capteur (σ)",
        "projector_wash": "Lavage projecteur",
    }
    N_BINS = 6   # nombre de bins pour les graphes par paramètre

    def __init__(self, n_tests: int):
        self.n_tests = n_tests
        self.gen      = BoardImageGenerator()
        self.detector = MoveDetector(
            C2R      = self.gen.H_cam2board,
            cam_size = (BoardImageGenerator.CAM_W, BoardImageGenerator.CAM_H),
        )
        self.detector.save_steps = False   # pas de sauvegarde image en mode auto
        self.records: list = []

    # ── Point d'entrée ────────────────────────────────────────────────────────

    def run(self):
        os.makedirs("test_captures", exist_ok=True)
        print(f"\nLancement de {self.n_tests} tests automatisés...\n")

        t_start = time.time()

        for i in range(self.n_tests):
            print(f"\r  Progression : {i + 1}/{self.n_tests}", end="", flush=True)
            self._run_one_test(i)

        elapsed = time.time() - t_start
        print(f"\n\nTerminé en {elapsed:.2f} s\n")

        self._print_summary()
        self._plot(elapsed)

    # ── Un test individuel ────────────────────────────────────────────────────

    def _run_one_test(self, idx: int):
        # État du plateau aléatoire (0-4 pions, pas de partie gagnée)
        self._random_board_state()

        # Case cible aléatoire parmi les cases vides
        empty = [(r, c) for r in range(3) for c in range(3)
                 if self.gen.board[r, c] == 0]
        if not empty:
            self.gen.reset()
            empty = [(r, c) for r in range(3) for c in range(3)]
        row, col = empty[np.random.randint(len(empty))]

        # Paramètres de distorsion aléatoires
        params = {k: float(np.random.uniform(*v))
                  for k, v in self.PARAM_RANGES.items()}

        # Frame de référence (état confirmé, sans nouveau pion, conditions neutres)
        ref = self.gen.board_to_camera(brightness=1.0, contrast=1.0, noise_std=5.0)
        self.detector.set_background(ref, n_warmup=30)

        # Frame de détection (avec forme organique sombre + distorsions)
        detect = self.gen.board_to_camera(
            brightness     = params["brightness"],
            contrast       = params["contrast"],
            noise_std      = params["noise_std"],
            projector_wash = params["projector_wash"],
            new_piece      = (row, col),
        )

        # Exécution des 3 pipelines
        record = {"row": row, "col": col, **params}
        for method, fn in [
            ("MOG2",     self.detector.detect_mog2),
            ("Adaptive", self.detector.detect_adaptive),
            ("Sigmoid",  self.detector.detect_sigmoid),
        ]:
            pos, _ = fn(detect, tag=f"auto_{idx:04d}_{method.lower()}")
            if pos is not None:
                dr, dc = board_pos_to_cell(pos)
                record[f"{method}_ok"] = bool(dr == row and dc == col)
            else:
                record[f"{method}_ok"] = False

        self.records.append(record)

    def _random_board_state(self):
        """Génère un état aléatoire avec 0-4 pions (sans vérifier victoire)."""
        self.gen.reset()
        n = np.random.randint(0, 5)
        cells = [(r, c) for r in range(3) for c in range(3)]
        np.random.shuffle(cells)
        for r, c in cells[:n]:
            self.gen.board[r, c] = np.random.choice([1, 2])

    # ── Résumé textuel ────────────────────────────────────────────────────────

    def _print_summary(self):
        total = len(self.records)
        print("─" * 45)
        print(f"  Résultats sur {total} tests")
        print("─" * 45)
        for m in self.METHODS:
            n_ok = sum(1 for r in self.records if r[f"{m}_ok"])
            pct  = 100.0 * n_ok / total if total else 0.0
            bar  = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
            print(f"  {m:8s}  {bar}  {n_ok:4d}/{total}  ({pct:5.1f}%)")
        print("─" * 45)

    # ── Graphique ─────────────────────────────────────────────────────────────

    def _plot(self, elapsed: float):
        try:
            import matplotlib.pyplot as plt
            import matplotlib.gridspec as gridspec
            import matplotlib.ticker as mticker
        except ImportError:
            print("matplotlib non disponible — graphique ignoré.")
            return

        params  = list(self.PARAM_RANGES.keys())
        total   = len(self.records)
        n_bins  = min(self.N_BINS, max(3, total // 8))

        # ── Layout : 3 lignes × 2 cols ────────────────────────────────────────
        # Ligne 0 : brightness | contrast
        # Ligne 1 : noise_std  | projector_wash
        # Ligne 2 : barre globale (colspan=2)
        fig = plt.figure(figsize=(13, 11))
        gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.32,
                                height_ratios=[1, 1, 0.85])

        axes_param = [fig.add_subplot(gs[r, c])
                      for r, c in [(0, 0), (0, 1), (1, 0), (1, 1)]]
        ax_global  = fig.add_subplot(gs[2, :])

        total_ok = {m: sum(1 for r in self.records if r[f"{m}_ok"])
                    for m in self.METHODS}

        fig.suptitle(
            f"Performances de détection  —  {total} tests  |  {elapsed:.1f} s",
            fontsize=14, fontweight="bold", y=0.98,
        )

        # ── Sous-graphes par paramètre ────────────────────────────────────────
        for ax, param in zip(axes_param, params):
            lo, hi = self.PARAM_RANGES[param]
            edges   = np.linspace(lo, hi, n_bins + 1)
            centers = (edges[:-1] + edges[1:]) / 2

            for m in self.METHODS:
                accs = []
                for b in range(n_bins):
                    subset = [r for r in self.records
                              if edges[b] <= r[param] < edges[b + 1]]
                    if subset:
                        accs.append(100.0 * np.mean([r[f"{m}_ok"] for r in subset]))
                    else:
                        accs.append(np.nan)

                # Masque NaN pour éviter les gaps dans la ligne
                valid = [(c, a) for c, a in zip(centers, accs)
                         if not np.isnan(a)]
                if valid:
                    xs, ys = zip(*valid)
                    ax.plot(xs, ys, "o-", color=self.COLORS[m], label=m,
                            linewidth=2, markersize=5, zorder=3)

            ax.axhline(50, color="gray", linestyle="--", alpha=0.35, linewidth=1)
            ax.set_xlabel(self.PARAM_LABELS[param], fontsize=10)
            ax.set_ylabel("Détection correcte (%)", fontsize=9)
            ax.set_xlim(lo, hi)
            ax.set_ylim(-5, 105)
            ax.yaxis.set_major_formatter(mticker.PercentFormatter())
            ax.grid(True, alpha=0.25)
            ax.legend(fontsize=8, loc="lower left")

        # ── Barre globale ─────────────────────────────────────────────────────
        x_pos = np.arange(len(self.METHODS))
        bars  = ax_global.bar(
            x_pos,
            [100.0 * total_ok[m] / total for m in self.METHODS],
            color=[self.COLORS[m] for m in self.METHODS],
            width=0.45, zorder=3,
        )
        ax_global.axhline(50, color="gray", linestyle="--", alpha=0.35, linewidth=1)
        ax_global.set_xticks(x_pos)
        ax_global.set_xticklabels(self.METHODS, fontsize=11)
        ax_global.set_ylabel("Précision globale (%)", fontsize=10)
        ax_global.set_ylim(0, 108)
        ax_global.yaxis.set_major_formatter(mticker.PercentFormatter())
        ax_global.grid(True, axis="y", alpha=0.25)
        ax_global.set_title("Précision globale par méthode", fontsize=11)

        # Étiquettes de valeur sur les barres
        for bar, m in zip(bars, self.METHODS):
            h   = bar.get_height()
            n   = total_ok[m]
            ax_global.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.5,
                f"{h:.1f}%\n({n}/{total})",
                ha="center", va="bottom", fontsize=9, fontweight="bold",
            )

        out = "test_captures/performance_graph.png"
        plt.savefig(out, dpi=150, bbox_inches="tight")
        print(f"Graphique sauvegardé → {out}")
        plt.show()


# ══════════════════════════════════════════════════════════════════════════════
#  Point d'entrée
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  AR TicTacToe — Banc de test automatisé")
    print("=" * 60)

    try:
        raw = input("\nNombre de tests à effectuer [défaut : 100] : ").strip()
        n = int(raw) if raw else 100
        if n <= 0:
            raise ValueError
    except ValueError:
        print("  Valeur invalide — utilisation de 100 tests par défaut.")
        n = 100

    AutoTester(n).run()


if __name__ == "__main__":
    main()
