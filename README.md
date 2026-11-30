# Klasifikasi Jenis Retakan Jalan dengan Support Vector Machine dan eXtreme Gradient Boosting

Repository ini berisi proyek akhir **Mata Kuliah Pengolahan Citra Digital (PCD)** oleh **Kelompok 3**. Proyek ini bertujuan untuk mengklasifikasikan tiga jenis retakan jalan, yaitu *Alligator Cracking*, *Longitudinal Cracking*, dan *Transverse Cracking*, menggunakan metode pengolahan citra digital dan machine learning.

Penelitian ini menggunakan kombinasi fitur tekstur, orientasi, serta morfologi dan topologi yang kemudian diklasifikasikan menggunakan **Support Vector Machine (SVM)** dan **Extreme Gradient Boosting (XGBoost)**.

## 👥 Anggota Kelompok 3

- **Ahmad Farhan Hidayat** — 25/559740/PA/23558  
- **Chelsea Christofera Antonioli Purnomo** — 25/558145/PA/23462  
- **Muhammad Gauza Faliha** — 25/555851/PA/23315  
- **Muhammad Fahri Nur Sya'bani** — 25/561997/PA/23695
- **Saktyaveshavatar Dharmesthabuddhi** — 25/566653/PA/23920

## Dataset

| Dataset | Sumber | Jumlah citra (3 kelas) |
|---|---|---|
| PaveBench (subset `Distress_Classification`) | [Hugging Face / arXiv](https://doi.org/10.48550/arXiv.2604.02804) | 8.987 |
| Pavement Cracks Computer Vision Dataset | [Roboflow Universe](https://universe.roboflow.com/wzhen-vt-edu/pavement-cracks-2wi3m) | 2.329 |

Kelas lain di luar tiga kelas retakan (misalnya *patch*, *pothole*, *rutting*) tidak digunakan.

Total 11.316 citra diperiksa dengan SHA-256, dan 203 citra PaveBench dikeluarkan karena konflik label atau salinan berlebih. Tersisa **11.113 citra**:

| Subset | Jumlah citra |
|---|---|
| Data latih | 8.664 |
| Data validasi | 1.313 |
| Data uji | 1.136 |

## Metodologi

1. **Peningkatan kualitas citra:** konversi *grayscale*, *Gaussian filtering* (kernel 5×5, σ = 2,5), CLAHE (*clip limit* 1,0, *tile grid* 8×8), dan *black bottom-hat transform* (elemen penstruktur 15×15).
2. **Segmentasi:** fusi spasial *Otsu thresholding* dan *Canny edge detection* (ambang 0,5 dan 1,0 kali ambang Otsu), dilasi 3×3, operasi AND, lalu penyaringan komponen terhubung (8 arah, luas minimum 30 piksel).
3. **Ekstraksi fitur (195 fitur):**

   | Kelompok fitur | Input | Jumlah |
   |---|---|---|
   | GLCM (4 sudut × 4 statistik) | Citra black bottom-hat | 16 |
   | Block-LBP (kisi 4×4, 10 bin) | Citra black bottom-hat | 160 |
   | Probabilistic Hough Transform | Masker akhir | 3 |
   | Morfologi dan topologi | Masker akhir | 16 |

4. **Representasi fitur:** penggabungan fitur (*concatenation*) dan standardisasi Z-score. Parameter standardisasi dihitung hanya dari data latih.
5. **Klasifikasi:** SVM (kernel RBF) dan XGBoost, dengan *hyperparameter tuning* berdasarkan *macro* F1 pada data validasi.
   - SVM: *grid search* 9 kombinasi, terpilih C = 16 dan γ = 0,006.
   - XGBoost: *random search* 10 konfigurasi (*seed* 42), terpilih kedalaman maksimum 7, 520 putaran *boosting*, dan *learning rate* 0,04709.
6. **Evaluasi:** *macro* F1, F1 per kelas, dan *confusion matrix* pada data uji. Model akhir dilatih ulang dengan gabungan data latih dan validasi (9.977 citra).

## Eksperimen

1. Perbandingan SVM dan XGBoost pada data gabungan.
2. Uji ablasi untuk melihat kontribusi tiap kelompok fitur.
3. Perbandingan pelatihan satu sumber dan pelatihan gabungan pada data uji yang sama per sumber.

## Hasil Utama

**Data uji gabungan (1.136 citra)**

| Model | Macro F1 | F1 Alligator | F1 Longitudinal | F1 Transverse |
|---|---|---|---|---|
| SVM | 0,7371 | 0,7517 | 0,7859 | 0,6736 |
| XGBoost | **0,7761** | 0,7985 | 0,7980 | 0,7319 |

**Pelatihan satu sumber vs gabungan (macro F1)**

| Data uji | Model | Satu sumber | Gabungan |
|---|---|---|---|
| PaveBench (889) | SVM | 0,7056 | 0,6795 |
| PaveBench (889) | XGBoost | 0,7218 | 0,7303 |
| Crack Dataset (247) | SVM | 0,9258 | 0,9144 |
| Crack Dataset (247) | XGBoost | 0,9299 | 0,9258 |

**Temuan utama**
- Gabungan seluruh fitur memberikan *macro* F1 validasi tertinggi (XGBoost 0,7815; SVM 0,7514). Block-LBP berkontribusi paling besar, sedangkan GLCM, PHT, serta morfologi dan topologi melengkapinya, terutama untuk kelas *transverse*.
- *Transverse* adalah kelas tersulit pada kedua model karena paling sering salah diprediksi sebagai *longitudinal*.
- XGBoost relatif stabil pada pelatihan gabungan, sedangkan kinerja SVM menurun pada kedua sumber.

**Keterbatasan**
- Pada PaveBench, tekstur aspal masih banyak ikut terdeteksi sebagai retakan, dan kinerja klasifikasinya (macro F1 0,68 sampai 0,73) lebih rendah daripada Crack Dataset (di atas 0,91).
- Segmentasi dinilai secara visual dan belum diukur secara kuantitatif.
- Penelitian ini hanya menggunakan *macro* F1 dan tidak mengukur kecepatan inferensi.

## Tools

Python, OpenCV, NumPy, Pandas, Matplotlib, Scikit-learn, XGBoost

## Status Proyek

Dalam pengembangan sebagai Proyek Akhir Mata Kuliah Pengolahan Citra Digital.

## Referensi Dataset

- D. Li, Z. Che, H. Zhang, D. Zhou, Z. Zhang, and Y. Han, "PaveBench: A versatile benchmark for pavement distress perception and interactive vision-language analysis," *arXiv*, 2026. doi: [10.48550/arXiv.2604.02804](https://doi.org/10.48550/arXiv.2604.02804)
- wzhen@vt.edu, "Pavement cracks Dataset," Roboflow Universe, 2022.
