# python3 -c "from setuptools import setup; from Cython.Build import cythonize; setup(ext_modules=cythonize('table_extractor.pyx', language_level=3))" build_ext --build-lib=build


import numpy as np
from PIL import Image
import cv2
from table_extractor import extract_table_mask_and_angle, rgb_to_gray


def process_document(img_path):
    arr = np.asarray(Image.open(img_path))
    gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)

    # 全自动完成预处理、3种版面表格提取、去噪与精准定角
    mask, angle = extract_table_mask_and_angle(gray, max_angle=10.0)
    cv2.imwrite("../test/mask4.png", mask)
    print("angle", angle)
    return mask, angle


if __name__ == "__main__":
    img_path = "/Users/songpingwang/Desktop/touzi/4.png"
    process_document(img_path)