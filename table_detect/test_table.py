# python3 -c "from setuptools import setup; from Cython.Build import cythonize; setup(ext_modules=cythonize('table_extractor.pyx', language_level=3))" build_ext --build-lib=build


import numpy as np
from PIL import Image
import cv2
import time
from table_extractor import extract_table_mask_and_angle


def process_document(img_path):
    arr = np.asarray(Image.open(img_path))
    gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]
    if height < 200 or width < 200:
        return

    t0 = time.time()
    mask, angle = extract_table_mask_and_angle(
        gray,
        max_angle=10.0,
        coarse_step=1.5,
        tolerance=0,
        keep_header_footer=False,
    )
    print("time", time.time() - t0)
    cv2.imwrite("../test/a4_mask.png", mask)
    print("angle", angle)
    mat = cv2.getRotationMatrix2D((height//2, width//2), angle, 1)
    arr_good = cv2.warpAffine(arr, mat, (width, height))
    mask_good = cv2.warpAffine(mask, mat, (width, height))

    cv2.imwrite("../test/a4_arr_good.png", arr_good)
    cv2.imwrite("../test/a4_mask_good.png", mask_good)


if __name__ == "__main__":
    img_path = "../test/a4.png"
    process_document(img_path)
