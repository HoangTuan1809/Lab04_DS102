# Lab 04 – SVM trên bộ dữ liệu Chest X-Ray (Pneumonia)
Phân loại ảnh X-quang phổi (NORMAL / PNEUMONIA) bằng SVM tuyến tính, đánh giá bằng Precision, Recall và F1-score.

## Các file:
`data.py`: Đọc ảnh, chuyển sang ảnh xám, resize về IMG_SIZE, chuẩn hoá pixel về [0, 1], gán nhãn NORMAL = -1 và PNEUMONIA = +1. Dữ liệu được cache ra đĩa và đọc bằng memmap để tiết kiệm RAM.

`svm.py`: Soft-margin SVM tự cài đặt bằng NumPy, huấn luyện bằng SGD với hinge loss. Có fit, predict, evaluate (Precision, Recall, F1).

`Assignment_03.py`: Huấn luyện SVM tự cài đặt bằng Numpy trên tập train và đánh giá trên tập test.

`Assignment_04.py`: Huấn luyện SVM của sklearn (SVC, kernel tuyến tính, dùng ma trận Gram tính theo khối để tiết kiệm RAM) và so sánh với SVM tự cài đặt bằng Numpy.

## Kết quả của 2 Assignment:
- Assignment_03:
  + Precision: 0.6707
  + Recall: 0.9974
  + F1-score: 0.8021
- Assignment_04:
  * SVM sklearn:
    + Precision: 0.7161
    + Recall: 0.9897
    + F1-score: 0.8310
  * SVM numpy:
    + Precision: 0.6707
    + Recall: 0.9974
    + F1-score: 0.8021
