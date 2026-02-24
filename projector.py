import constants as cst
import numpy as np

import cv2 as cv
import cv2.aruco as aruco
import coreAR

class Projector:
    def __init__(self):

        # Initialize the projector image and fill it with gray
        self.matDraw = np.zeros((cst.PROJ_WIDTH, cst.PROJ_HEIGHT, 3), np.uint8)
        self.matDraw[:] = cst.GRAY

        # Create the projector window and place it on the second screen
        cv.namedWindow(cst.WINDOW_PROJECTOR, cv.WINDOW_NORMAL)
        cv.moveWindow(cst.WINDOW_PROJECTOR, cst.FIRST_SCREEN_WIDTH, 0)
        cv.setWindowProperty(cst.WINDOW_PROJECTOR, cv.WND_PROP_FULLSCREEN, cv.WINDOW_FULLSCREEN)

        # Display the projector image
        cv.imshow(cst.WINDOW_PROJECTOR, self.matDraw)
        cv.waitKey(1)
    
    def drawBlack(self):
        ## DONE : Fill the image with black and display it
        self.matDraw = np.zeros((cst.PROJ_HEIGHT, cst.PROJ_WIDTH, 3), np.uint8)
        self.matDraw[:] = cst.BLACK

    def drawMarkers(self):
        newPts = []
        newIds = []

        # Initialize the projector image and fill it with white
        ## DONE
        self.matDraw = np.zeros((cst.PROJ_HEIGHT, cst.PROJ_WIDTH, 3), np.uint8)
        self.matDraw[:] = cst.WHITE

        # Get the first marker id
        nMarker = np.random.randint(1, 250)

        # Define parameters
        sizeMarker = int(self.matDraw.shape[0]/15.0)
        nMarkersX = int(self.matDraw.shape[1]/1.5/sizeMarker)
        nMarkersY = int(self.matDraw.shape[0]/1.5/sizeMarker)

        for i in range(nMarkersX):
            for j in range(nMarkersY):
                # Add the id to the list
                ## DONE
                newIds.append(nMarker)

                # Compute the position of the marker and add the marker to the list
                corner = ((0.5+i*1.5)*sizeMarker, (0.5+j*1.5)*sizeMarker)
                ## DONE : add the marker's corner coordinate to the list
                newPts.append(corner)

                # Draw the marker
                arucoDict = aruco.getPredefinedDictionary(aruco.DICT_5X5_250)
                ## DONE : img = aruco.drawMarker(...)
                img = aruco.generateImageMarker(arucoDict, nMarker, sizeMarker)

                # Add third channel
                img = cv.cvtColor(img, cv.COLOR_GRAY2BGR)

                # Draw the marker in the projector (! x and y are inverted)
                self.matDraw[int(corner[1]):int(corner[1]+sizeMarker), int(corner[0]):int(corner[0]+sizeMarker)] = img
                
                # Get the next marker id
                nMarker = (nMarker+1)%250
        
        # Display the image
        ## DONE
        cv.imshow(cst.WINDOW_PROJECTOR, self.matDraw)

        return newPts, newIds
                
    def draw(self, mat):
        """
        Déforme l'image d'entrée pour qu'elle corresponde à la perspective 
        du projecteur et l'affiche.
        """
        # On vérifie que la matrice d'homographie H a bien été calculée
        if hasattr(self, 'H') and self.H is not None:
            # On applique la transformation de perspective
            # mat: l'image source (ex: le plateau de jeu)
            # self.H: la matrice calculée pendant la calibration
            # (cst.PROJ_WIDTH, cst.PROJ_HEIGHT): la taille de sortie (résolution projecteur)
            self.matDraw = cv.warpPerspective(mat, self.H, (cst.PROJ_WIDTH, cst.PROJ_HEIGHT))
            
            # Affichage sur la fenêtre du projecteur
            cv.imshow(cst.WINDOW_PROJECTOR, self.matDraw)
            cv.waitKey(1)
        else:
            print("Erreur : La matrice d'homographie H n'est pas définie. Calibrez le projecteur d'abord.")


    def checkCalibration(self):
        # Create an image in real space
        mat = np.zeros(cst.BOARD_MAX_SIZE + (3,), np.uint8)

        # Fill the image with white
        ## DONE 
        mat[:] = cst.WHITE

        # Draw a rectangle around the board
        ## DONE  cv.rectangle(...)
        cv.rectangle(mat, cst.MARKER_B1_TL, cst.MARKER_B1_BR, cst.RED, 2)

        # Draw a square for the playing area
        ## DONE  cv.rectangle(...)
        cv.rectangle(mat, (cst.MARKER_B1_TL[0]+50, cst.MARKER_B1_TL[1]+50), (cst.MARKER_B1_BR[0]-50, cst.MARKER_B1_BR[1]-50), cst.GREEN, 2)
        
        # Warp the image in the projector space and display it
        ## DONE 
        self.draw(mat)


# Test function in case this file is called directly
if __name__ == "__main__":
    # Create the projector
    proj = Projector()

    # Try to draw the black screen
    try:
        proj.drawBlack()
    except:
        print("Failed to draw black screen.")

    cv.waitKey(1000)

    # Try to draw the markers
    try:
        proj.drawMarkers()
        if cv.waitKey(0) == 27 :
            pass
    except:
        print("Failed to draw the markers.")
    
    cv.waitKey(1000)

    # Try to draw the calibration image
    try:
        proj.checkCalibration()
    except:
        print("Failed to draw the calibration image.")

    cv.waitKey(1000)