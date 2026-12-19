import numpy as np
import cv2
from PIL import Image
from .matlab_cp2tform import get_similarity_transform_for_cv2

DEFAULT_CROP_SIZE = (96, 112)

def reference_landmark(output_size=None):
    ref_array = np.array([[38.29459953, 51.69630051],
                        [73.53179932, 51.50139999],
                        [56.02519989, 71.73660278],
                        [41.54930115, 92.3655014],
                        [70.72990036, 92.20410156]])
    if output_size is None:
        return ref_array
    
    scale_factor = max(output_size) / 112
    ref_array = ref_array * scale_factor

    # offset =  (min(output_size) - 112 * scale_factor) / 2

    # ref_array[:, 1] += offset probably 112 by 112 amready
    return ref_array

def get_align_transform_and_crop(src_img,
                       facial_pts,
                       reference_pts=None,
                       crop_size=(112, 112),):
    ref_pts = np.float32(reference_pts)
    ref_pts_shp = ref_pts.shape

    if ref_pts_shp[0] == 2:
        ref_pts = ref_pts.T

    src_pts = np.float32(facial_pts)
    src_pts_shp = src_pts.shape

    if src_pts_shp[0] == 2:
        src_pts = src_pts.T
    src_img_array = np.array(src_img)
    assert src_img_array.shape[0] >= crop_size[0] and src_img_array.shape[1] >= crop_size[1]
    tfm = get_similarity_transform_for_cv2(src_pts, ref_pts)
    face_img = cv2.warpAffine(src_img_array, tfm,src_img_array.shape[:2])
    center_coord = face_img.shape[0]//2, face_img.shape[1]//2
    ### center crop the face image using crop size, i.e. at 
    face_img = face_img[center_coord[0]-crop_size[0]//2:center_coord[0]+crop_size[0]//2, center_coord[1]-crop_size[1]//2:center_coord[1]+crop_size[1]//2]
    face_img = Image.fromarray(face_img)

    return face_img, tfm

def warp_and_crop_face(src_img,
                       facial_pts,
                       reference_pts=None,
                       crop_size=(112, 112),
                       ):

    ref_pts = np.float32(reference_pts)
    ref_pts_shp = ref_pts.shape

    if ref_pts_shp[0] == 2:
        ref_pts = ref_pts.T

    src_pts = np.float32(facial_pts)
    src_pts_shp = src_pts.shape

    if src_pts_shp[0] == 2:
        src_pts = src_pts.T

    tfm = get_similarity_transform_for_cv2(src_pts, ref_pts)
    face_img = cv2.warpAffine(np.array(src_img), tfm, (crop_size[0], crop_size[1]))
    face_img = Image.fromarray(face_img)

    return face_img, tfm