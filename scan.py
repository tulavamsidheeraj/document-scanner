import cv2
import imutils
from skimage.filters import threshold_local
from imutils.perspective import four_point_transform
import argparse

ap=argparse.ArgumentParser()
ap.add_argument("image",help="Path of the image (ABSOLUTE)")
args=vars(ap.parse_args())

image=cv2.imread(args["image"])
if image is None:
    raise FileNotFoundError(f"Could not open image at: {args['image']}")
ratio=image.shape[0]/500.0
orig=image.copy()
image=imutils.resize(image,height=500)

grayImage=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
grayImage=cv2.GaussianBlur(grayImage,(7,7),0)
edgedImage=cv2.Canny(grayImage,75,200)


cntrs=cv2.findContours(edgedImage.copy(),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
cntrs=imutils.grab_contours(cntrs)
cntrs=sorted(cntrs,key=cv2.contourArea,reverse=True)[:5]

for c in cntrs:
    peri=cv2.arcLength (c,True)
    approx=cv2.approxPolyDP(c,0.04*peri,True)
    if (len(approx)==4):
        screenCntr=approx
        break
reshapedImage=screenCntr.reshape(4,2)*ratio
warpedImage=four_point_transform(orig,reshapedImage)


warpedImage=cv2.cvtColor(warpedImage,cv2.COLOR_BGR2GRAY)
T=threshold_local(warpedImage,11,offset=10,method="gaussian")

warpedImage=(warpedImage>T).astype("uint8")*255


cv2.imshow("Original",imutils.resize(orig,height=600))
cv2.imshow("Scanned Document", imutils.resize(warpedImage,height=600))

cv2.waitKey(0)
cv2.destroyAllWindows()