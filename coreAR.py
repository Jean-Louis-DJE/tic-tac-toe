import cv2 as cv
import cv2.aruco as aruco
import numpy as np
from collections import deque
from dataclasses import dataclass
from typing import Optional
import os
import time

import constants as cst


# ══════════════════════════════════════════════════════════════════════════════
#  KalmanTracker  (interne — utilisé uniquement par CoreAR)
# ══════════════════════════════════════════════════════════════════════════════

class _KalmanTracker:
    """
    Filtre de Kalman 2D — état [x, y, vx, vy], mesure [x, y].
    Lisse la position et rejette les sauts anormaux (bruit d'éclairage).
    """

    def __init__(self, max_jump_px: float = 120.0):
        self._max_jump    = max_jump_px
        self._initialized = False

        kf = cv.KalmanFilter(4, 2)
        dt = 1.0

        kf.transitionMatrix = np.array([
            [1, 0, dt, 0],
            [0, 1,  0, dt],
            [0, 0,  1,  0],
            [0, 0,  0,  1],
        ], dtype=np.float32)

        kf.measurementMatrix = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ], dtype=np.float32)

        kf.processNoiseCov     = np.eye(4, dtype=np.float32) * 1e-2
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1e-1
        kf.errorCovPost        = np.eye(4, dtype=np.float32)

        self._kf = kf

    def update(self, pos: np.ndarray) -> np.ndarray:
        """Retourne la position lissée. Rejette les sauts > max_jump_px."""
        meas = np.array([[pos[0]], [pos[1]]], dtype=np.float32)

        if not self._initialized:
            self._kf.statePost = np.array(
                [[pos[0]], [pos[1]], [0.], [0.]], dtype=np.float32
            )
            self._initialized = True
            return pos.copy()

        pred     = self._kf.predict()
        pred_pos = np.array([pred[0, 0], pred[1, 0]])

        if float(np.linalg.norm(pos - pred_pos)) > self._max_jump:
            return pred_pos          # saut anormal → on garde la prédiction

        corr = self._kf.correct(meas)
        return np.array([corr[0, 0], corr[1, 0]])

    def reset(self):
        self._initialized = False


# ══════════════════════════════════════════════════════════════════════════════
#  CoreAR
# ══════════════════════════════════════════════════════════════════════════════

class CoreAR:
    """
    Calibration caméra/projecteur et détection de mouvement robuste.

    Les signatures publiques (calibrateCamera, calibrateProjector,
    findMove, storeRefFrame) sont identiques à l'original pour rester
    compatibles avec le reste du projet.

    Améliorations de findMove()
    ---------------------------
    - CLAHE avant MOG2  → robustesse à l'éclairage variable
    - MOG2 adaptatif    → fond mis à jour en continu (remplace absdiff + refFrame)
    - Score de confiance composite → filtre les faux positifs
    - Confirmation temporelle (2 frames consécutives)
    - Filtre de Kalman  → lissage + rejet des sauts anormaux
    - Seuil d'aire relatif → indépendant de la résolution

    storeRefFrame() est conservée (rétrocompatibilité) mais réinitialise
    aussi le fond MOG2 pour un démarrage propre.
    """

    # ── paramètres de détection (modifiables après instanciation) ─────────
    _WORK_WIDTH         = 640     # largeur de traitement interne
    _MIN_AREA_RATIO     = 0.0004  # aire min relative à la frame de travail
    _CONFIRM_FRAMES     = 2       # frames consécutives pour valider
    _MORPH_KS           = 5       # taille kernel morphologique

    # Paramètres sigmoïde (pipeline de détection)
    _SIGMOID_CENTER     = 25      # niveau de diff correspondant au bruit de fond
    _SIGMOID_STEEPNESS  = 0.20    # pente de la sigmoïde (plus élevé = transition nette)
    _SIGMOID_BINARY_THR = 160     # seuil binaire final après sigmoïde [0–255]

    # Paramètres détection par case (pipeline contours)
    _CELL_THRESHOLD_MIN = 0.20    # fraction min de la case couverte par les contours
    _CELL_THRESHOLD_MAX = 0.6
    _CANNY_LOW      = 20
    _CANNY_HIGH     = 80
    _CLOSE_K        = 5       # kernel fermeture morphologique (px)

    # ── constructeur ──────────────────────────────────────────────────────

    def __init__(self, cam, proj):
        self.cam  = cam
        self.proj = proj

        # Matrices de calibration (remplies par calibrateCamera / calibrateProjector)
        self.C2R = None
        self.R2P = None

        # ── composants internes de détection de mouvement ─────────────────
        self._clahe  = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._kalman = _KalmanTracker()
        self._recent: deque[bool] = deque(maxlen=self._CONFIRM_FRAMES)
        self._kernel = cv.getStructuringElement(
            cv.MORPH_ELLIPSE, (self._MORPH_KS, self._MORPH_KS)
        )
        self._work_area: int  = 0
        self._scale: float    = 1.0

        # Référence redimensionnée (gray brut) pour le pipeline sigmoïde
        self._ref_gray_norm: Optional[np.ndarray] = None

        # Référence en espace plateau + coordonnées des 9 cases (pipeline contours)
        self._ref_board_gray: Optional[np.ndarray] = None
        self._cell_coords: dict = {}    # (row, col) -> (x0, y0, x1, y1)

        # refFrame conservé pour rétrocompatibilité avec storeRefFrame()
        self.refFrame = None

        # Folder where motion snapshots are saved
        self._capture_dir = "captures"
        os.makedirs(self._capture_dir, exist_ok=True)

    # ══════════════════════════════════════════════════════════════════════
    #  Méthodes publiques — signatures identiques à l'original
    # ══════════════════════════════════════════════════════════════════════

    def calibrateCamera(self):
        """Détecte les 4 marqueurs ArUco du plateau et calcule C2R."""
        self.proj.drawBlack()
        cornersCamera = []
        cornersBoard  = []

        dictionary = aruco.getPredefinedDictionary(aruco.DICT_6X6_250)
        parameters = aruco.DetectorParameters()
        detector   = aruco.ArucoDetector(dictionary, parameters)

        while len(cornersCamera) < 4:
            frame = self.cam.getFrame()
            markers, ids, _ = detector.detectMarkers(frame)

            nbCornersDetected = 0
            cornersCamera.clear()
            cornersBoard.clear()

            if ids is not None:
                for i in range(len(ids)):
                    if ids[i] == cst.N_MARKER_B1_TR:
                        cornersCamera.append(markers[i][0][0])
                        cornersBoard.append(cst.MARKER_B1_TR)
                        nbCornersDetected += 1

                    if ids[i] == cst.N_MARKER_B1_TL:
                        cornersCamera.append(markers[i][0][0])
                        cornersBoard.append(cst.MARKER_B1_TL)
                        nbCornersDetected += 1

                    if ids[i] == cst.N_MARKER_B1_BR:
                        cornersCamera.append(markers[i][0][0])
                        cornersBoard.append(cst.MARKER_B1_BR)
                        nbCornersDetected += 1

                    if ids[i] == cst.N_MARKER_B1_BL:
                        cornersCamera.append(markers[i][0][0])
                        cornersBoard.append(cst.MARKER_B1_BL)
                        nbCornersDetected += 1

            if nbCornersDetected == 4:
                self.C2R, _ = cv.findHomography(
                    np.array(cornersCamera), np.array(cornersBoard)
                )
                self.cameraIsCalibrated = True

                resultFrame = frame.copy()
                aruco.drawDetectedMarkers(resultFrame, markers, ids)
                cv.imshow(cst.WINDOW_MAIN, resultFrame)
                cv.waitKey(1)
            else:
                cornersCamera.clear()
                cornersBoard.clear()

    def calibrateProjector(self):
        """Projette des marqueurs ArUco, les détecte via la caméra et calcule R2P."""
        pointsCamera    = []
        pointsProjector = []

        dictionary = aruco.getPredefinedDictionary(aruco.DICT_5X5_250)
        detector   = aruco.ArucoDetector(dictionary, aruco.DetectorParameters())

        while len(pointsCamera) < 8:
            pointsCamera.clear()
            pointsProjector.clear()

            markersPts, markersId = self.proj.drawMarkers()

            cv.waitKey(1000)

            frame = self.cam.getFrame()
            markers, ids, _ = detector.detectMarkers(frame)

            if ids is not None:
                for i in range(len(ids)):
                    if ids[i] in markersId:
                        idx = markersId.index(ids[i])
                        pointsCamera.append(markers[i][0][0])
                        pointsProjector.append(markersPts[idx])

        pts_cam_array   = np.array([pointsCamera], dtype=np.float32)
        pointsReal      = cv.perspectiveTransform(pts_cam_array, self.C2R)[0]
        pointsProjector = np.array(pointsProjector, dtype=np.float32)

        self.proj.H, _ = cv.findHomography(pointsReal, pointsProjector)
        self.R2P = self.proj.H

    def findMove(self):
        """
        Détecte le prochain coup par analyse de contours case par case.

        Pipeline
        --------
        1. Capture la frame caméra et dessine l'overlay du plateau dessus
           (contour rouge + grille cyan) — les coordonnées des cases sont
           enregistrées dans self._cell_coords (initialisé par storeRefFrame).
        2. Projette la frame en espace plateau (warpPerspective via C2R).
        3. Calcule la différence absolue avec la référence plateau.
        4. Pour chaque case (ROI dans l'image diff) :
             Canny → fermeture morphologique → findContours
             Si l'aire totale des contours >= _CELL_THRESHOLD × aire_case
             → coup détecté dans cette case.
        5. Retourne le centre de la case en coordonnées plateau (np.ndarray [x,y])
           ou None si aucun coup détecté.
        """
        frame = self.cam.getFrame()

        # ── 1. Validation ──────────────────────────────────────────────────
        if not self._valid_frame(frame):
            return None

        if self.C2R is None or self._ref_board_gray is None:
            return None

        # ── 2. Overlay du plateau sur la frame caméra ─────────────────────
        self._draw_board_overlay(frame)
        cv.imshow(cst.WINDOW_MAIN, frame)

        # ── 3. Projection en espace plateau ───────────────────────────────
        board = cv.warpPerspective(
            frame, self.C2R,
            (cst.BOARD_MAX_SIZE[0], cst.BOARD_MAX_SIZE[1]),
        )
        board_gray = cv.cvtColor(board, cv.COLOR_BGR2GRAY)

        # ── 4. Différence avec la référence ───────────────────────────────
        diff = cv.absdiff(self._ref_board_gray, board_gray)

        # ── 5. Analyse case par case ──────────────────────────────────────
        for _, (x0, y0, x1, y1) in self._cell_coords.items():
            if self._cell_has_piece(diff, x0, y0, x1, y1):
                cx = float(x0 + x1) / 2.0
                cy = float(y0 + y1) / 2.0
                # Snapshot de debug
                filename = os.path.join(
                    self._capture_dir, f"frame_{time.time():.3f}.jpg"
                )
                cv.imwrite(filename, frame)
                return np.array([cx, cy])

        return None

    def storeRefFrame(self):
        """
        Capture la frame de référence.
        - Stocke le gray redimensionné pour le diff sigmoïde (rétrocompatibilité).
        - Projette en espace plateau (warpPerspective) et mémorise la référence
          board-space ainsi que les coordonnées (x0,y0,x1,y1) des 9 cases.
        """
        frame = self.cam.getFrame()
        if frame is None:
            return
        self.refFrame = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

        # Référence redimensionnée (gray brut) : utilisée par le diff sigmoïde
        small, _ = self._resize(frame)
        self._ref_gray_norm = cv.cvtColor(small, cv.COLOR_BGR2GRAY)

        # Référence et coordonnées en espace plateau
        if self.C2R is not None:
            board = cv.warpPerspective(
                frame, self.C2R,
                (cst.BOARD_MAX_SIZE[0], cst.BOARD_MAX_SIZE[1]),
            )
            self._ref_board_gray = cv.cvtColor(board, cv.COLOR_BGR2GRAY)

            ex, ey = cst.EDGE_SIZE
            self._cell_coords = {
                (r, c): (
                    ex + c * cst.SQUARE_SIZE,
                    ey + r * cst.SQUARE_SIZE,
                    ex + (c + 1) * cst.SQUARE_SIZE,
                    ey + (r + 1) * cst.SQUARE_SIZE,
                )
                for r in range(3) for c in range(3)
            }

        # Réinitialisation Kalman
        self._kalman.reset()
        self._recent.clear()
        self._work_area = 0

    # ══════════════════════════════════════════════════════════════════════
    #  Helpers privés
    # ══════════════════════════════════════════════════════════════════════

    @staticmethod
    def _valid_frame(frame) -> bool:
        return (
            frame is not None
            and isinstance(frame, np.ndarray)
            and frame.ndim == 3
            and frame.shape[2] == 3
            and frame.size > 0
        )

    def _resize(self, frame: np.ndarray):
        h, w = frame.shape[:2]
        if w <= self._WORK_WIDTH:
            return frame, 1.0
        scale = self._WORK_WIDTH / w
        small = cv.resize(
            frame, (self._WORK_WIDTH, int(h * scale)),
            interpolation=cv.INTER_LINEAR,
        )
        return small, scale

    @staticmethod
    def _biggest_contour(contours):
        biggest, max_area = None, 0.0
        for cnt in contours:
            a = cv.contourArea(cnt)
            if a > max_area:
                max_area, biggest = a, cnt
        return biggest, max_area

    def _draw_board_overlay(self, frame: np.ndarray):
        """
        Superpose sur frame (espace caméra) :
          - le contour du plateau en rouge
          - la grille 3×3 en cyan
        Utilise l'inverse de C2R pour transformer les coordonnées plateau
        en coordonnées caméra.
        """
        if self.C2R is None:
            return
        R2C = np.linalg.inv(self.C2R)
        ex, ey = cst.EDGE_SIZE
        sx = cst.BOARD_MAX_SIZE[0] - ex
        sy = cst.BOARD_MAX_SIZE[1] - ey

        # Contour du plateau (rouge)
        board_pts = np.array(
            [[[ex, ey]], [[sx, ey]], [[sx, sy]], [[ex, sy]]], dtype=np.float32
        )
        board_cam = cv.perspectiveTransform(board_pts, R2C).astype(np.int32)
        cv.polylines(frame, [board_cam], True, (0, 0, 255), 2)

        # Grille 3×3 (cyan) — 4 lignes verticales + 4 horizontales
        for k in range(4):
            x_r = ex + k * cst.SQUARE_SIZE
            pts = np.array([[[x_r, ey]], [[x_r, sy]]], dtype=np.float32)
            cam_pts = cv.perspectiveTransform(pts, R2C).astype(np.int32)
            cv.line(frame, tuple(cam_pts[0][0]), tuple(cam_pts[1][0]), (255, 255, 0), 1)

            y_r = ey + k * cst.SQUARE_SIZE
            pts = np.array([[[ex, y_r]], [[sx, y_r]]], dtype=np.float32)
            cam_pts = cv.perspectiveTransform(pts, R2C).astype(np.int32)
            cv.line(frame, tuple(cam_pts[0][0]), tuple(cam_pts[1][0]), (255, 255, 0), 1)

    def _cell_has_piece(
        self,
        diff: np.ndarray,
        x0: int, y0: int,
        x1: int, y1: int,
    ) -> bool:
        """
        Retourne True si la région diff[y0:y1, x0:x1] contient des contours
        fermés dont l'aire totale couvre au moins _CELL_THRESHOLD de la case.

        Pipeline : Canny → fermeture morphologique → findContours → somme des aires.
        """
        cell_area = float((y1 - y0) * (x1 - x0))
        if cell_area == 0:
            return False

        roi = diff[y0:y1, x0:x1]

        edges = cv.Canny(roi, self._CANNY_LOW, self._CANNY_HIGH)
        kernel = cv.getStructuringElement(
            cv.MORPH_RECT, (self._CLOSE_K, self._CLOSE_K)
        )
        # ── 4b. Sauvegarde de l'image des contours (Canny + fermeture sur le diff) ──
        
        # _closed = cv.morphologyEx(edges, cv.MORPH_CLOSE, kernel)
        # cv.imwrite(
        #     os.path.join(self._capture_dir, f"contours_{time.time():.3f}.jpg"),
        #     _closed,
        # )
        closed = cv.morphologyEx(edges, cv.MORPH_CLOSE, kernel)
        cnts, _ = cv.findContours(closed, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)

        filled = sum(cv.contourArea(c) for c in cnts)
        print(f" OK {filled / cell_area}")
        return (filled / cell_area) >= self._CELL_THRESHOLD_MIN and (filled / cell_area) <= self._CELL_THRESHOLD_MAX

