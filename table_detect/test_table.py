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

    # 全自动完成预处理、3种版面表格提取、去噪与精准定角
    # t0 = time.time()
    # mask, angle = extract_table_mask_and_angle(gray, max_angle=10.0)
    # print("time", time.time() - t0)
    #
    # cv2.imwrite("../test/mask3.png", mask)
    # print("angle", angle)

    t0 = time.time()
    mask, angle = extract_table_mask_and_angle(
        gray,
        max_angle=10.0,
        coarse_step=1.5,
        tolerance=0,
        keep_header_footer=False,
    )
    print("time", time.time() - t0)
    cv2.imwrite("../test/mask3.png", mask)
    print("angle", angle)
    return mask, angle

if __name__ == "__main__":
    img_path = "/Users/songpingwang/Desktop/touzi/3.png"
    process_document(img_path)