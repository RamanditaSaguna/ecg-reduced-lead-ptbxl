# Klasifikasi Penyakit Jantung pada ECG *Single-Lead* dan *Reduced-Lead* Menggunakan ResNet pada Dataset PTB-XL

Repositori kode dan hasil untuk Tugas Akhir (*Undergraduate Thesis*) dengan judul di atas,
Program Studi S-1 Rekayasa Kecerdasan Artifisial, Departemen Teknik Informatika,
Institut Teknologi Sepuluh Nopember, 2026. Pemilik: Ramandita Ahmad Saguna.
Repositori: `github.com/RamanditaSaguna/ecg-reduced-lead-ptbxl`. Buku TA, Lampiran D.

Penelitian ini mengukur seberapa besar kinerja klasifikasi lima kelas diagnosis PTB-XL (NORM, MI, STTC, CD, HYP) turun
ketika jumlah *lead* ECG dikurangi. Satu ResNet satu dimensi dilatih pada 17 set *lead* (12 *lead*, 6 *limb lead*,
I+II+V2, I+II+V1, I+II, dan setiap *single-lead*), masing-masing dengan lima *seed*, sehingga ada 85 model.
Repositori ini adalah penelitian, bukan alat diagnosis.

## Angka utama (sama dengan buku; semuanya dihitung ulang dari `results/` oleh `tools/check_readme_numbers.py`)

| Hasil pada *fold* 10 | Nilai | Sumber |
|---|---|---|
| *Macro-AUC* 12 *lead*, rata-rata 5 *seed* | 0,9217 (selang 95% 0,914-0,929) | `results/step8/per_set.csv`, `ci95.csv` |
| Set terdekat: I+II+V2 | 0,9129 | `results/step8/per_set.csv` |
| I+II | 0,8926 | `results/step8/per_set.csv` |
| 6 *limb lead* | 0,8925 | `results/step8/per_set.csv` |
| *Single-lead* terbaik: V6 | 0,8665 | `results/step8/per_set.csv` |
| *Single-lead* terendah: III | 0,7857 | `results/step8/per_set.csv` |
| Selisih I+II+V2 terhadap I+II (analisis tambahan setelah *fold* 10 dibuka, Buku TA Subbab 4.1.2 dan 4.2.1) | 0,020 | `results/step8/per_set.csv` (selisih dua baris di atas) |
| Set yang lebih rendah dari 12 *lead* (selang Bonferroni 99,69% tanpa nol) | 16 dari 16 | `results/step8/diff_vs_12leads.csv` |

*Macro-AUC* adalah rata-rata AUC dari lima kelas. Untuk setiap set *lead*, *macro-AUC* dihitung per *seed*,
lalu kelima nilai tersebut dirata-ratakan (`notebooks/builders/make_step8_nb.py`, baris 180-188).

## Data

PTB-XL 1.0.3 (P. Wagner dkk., 2020), dari PhysioNet: https://physionet.org/content/ptb-xl/1.0.3/
Lisensi data: Creative Commons Attribution 4.0 International (CC BY 4.0). Lihat `DATA_LICENSE.md`.

Selain 20 rekaman contoh di `demo/records/`, sinyal PTB-XL **tidak** disimpan di repositori ini. Setiap *notebook* mengunduh sendiri berkas PTB-XL dari PhysioNet
dan memeriksa SHA256 setiap berkas terhadap `SHA256SUMS.txt` resmi (43.600 berkas).
Yang disimpan di `results/` hanya `ecg_id`, `patient_id` (sudah dipseudonimkan oleh penyusun PTB-XL), label kelas,
dan *output* model.

## Isi repositori

| Folder / berkas | Isi |
|---|---|
| `DESIGN.md` | Rancangan yang dibekukan sebelum *fold* 10 dibuka (sha256 `0268685f...`, tidak diubah). Angka sumber di dalamnya dijelaskan di `DESIGN_REFERENCES.md`. |
| `notebooks/step4_tests.ipynb` | Pengujian rancangan pada *fold* 9 (Buku TA Subbab 3.1.3). |
| `notebooks/step7_train.ipynb` | Pelatihan 85 model pada *folds* 1-8, penilaian *fold* 9. |
| `notebooks/step8_fold10.ipynb` | Pembukaan *fold* 10 satu kali, AUC, F1, *bootstrap*, Bonferroni, lokasi infark. |
| `notebooks/checks/rerun_seed1.ipynb` | Pemeriksaan ulang: 12 *lead* *seed* 1 dilatih lagi dari *runtime* kosong (15 Nov 2026). |
| `notebooks/builders/` | Skrip Python yang membuat keempat *notebook* di atas. Kode sel di *notebook* sama persis dengan *output* skrip ini. |
| `results/step4/` | Hasil per *epoch* dan log pengujian rancangan. |
| `results/step7/` | `config.json` (rata-rata dan simpangan *global scaling* dari *folds* 1-8), hasil per *epoch*, log, label dan `ecg_id` *fold* 9, prediksi *fold* 9 setiap model (`val_preds/`). |
| `results/step8/` | Hasil *fold* 10: per model, per set, selang 95%, selisih terhadap 12 *lead*, lokasi infark, *threshold* dari *fold* 9, prediksi setiap model (`test_preds/`), sampel *bootstrap* (`bootstrap.npz`), log. |
| `results/checks/rerun_output.txt` | Seluruh *output* pemeriksaan ulang. |
| `demo/` | Halaman demo untuk sidang (lihat bagian Demo di bawah) dan 20 rekaman PTB-XL yang dipakainya. |
| `tools/check_readme_numbers.py` | Menghitung ulang angka di README ini dari `results/`. |

*Notebook* di sini adalah salinan yang benar-benar dijalankan di Google Colab, lengkap dengan *output*-nya.
*Weight* model (85 berkas `.keras`, sekitar 585 MB) tidak dimasukkan karena ukurannya. *Weight* tersebut dibuat oleh
`step7_train.ipynb` di folder Google Drive `ECG-Thesis-v2/step7/models/` milik penulis dan dapat diminta kepada penulis.

## Menjalankan ulang, langkah demi langkah

Semua komputasi berat berjalan di Google Colab dengan GPU L4. Pelatihan 85 model butuh sekitar 176 menit (sekitar 2,9 jam).

1. Buat folder `ECG-Thesis-v2` di Google Drive Anda (*notebook* memakai jalur `/content/drive/MyDrive/ECG-Thesis-v2`).
2. Opsional: buat ulang *notebook* dari skrip, misalnya `python notebooks/builders/make_step7_nb.py`.
3. Buka `notebooks/step4_tests.ipynb` di Colab, pilih GPU L4, jalankan semua sel. Hanya *fold* 1-9 yang dipakai.
4. Buka `notebooks/step7_train.ipynb`, jalankan semua sel. Hasilnya: 85 model, `config.json`, prediksi *fold* 9.
   Jika *runtime* terputus, jalankan lagi; *run* yang sudah selesai dilewati.
5. Buka `notebooks/step8_fold10.ipynb`, jalankan semua sel. *Notebook* ini memeriksa dulu bahwa tiga model yang dimuat ulang
   mengulang prediksi *fold* 9 yang tersimpan (selisih di bawah 0,001), menyimpan *threshold* dari *fold* 9,
   lalu membuka *fold* 10 satu kali.
6. Bandingkan berkas di Drive `ECG-Thesis-v2/step8/` dengan `results/step8/` di repositori ini.
   Hasil GPU dapat berbeda sedikit antar-*run*; pemeriksaan ulang 15 Nov 2026 memberi 0,9244 terhadap 0,9232 tersimpan
   (*macro-AUC* *fold* 9, 12 *lead*, *seed* 1).

## Asal setiap tabel dan gambar di buku

| Buku | Berkas |
|---|---|
| Tabel 3.5 (jumlah rekaman dan contoh positif) | `results/step7/step7_log.txt`, `results/step8/step8_log.txt` |
| Tabel 3.4, Gambar 3.5 (pengujian rancangan pada *fold* 9) | `results/step4/step4_epochs.csv`, `step4_log.txt` |
| Gambar 4.1 (kurva per *epoch*) | `results/step7/step7_epochs.csv` |
| Tabel 4.1 (12 *lead* per kelas) | `results/step8/per_set.csv`, `ci95.csv`; contoh positif dari `step8_log.txt` |
| Tabel 4.2 (perbandingan dengan *benchmark*) | `results/step8/per_set.csv`, `ci95.csv`; nilai *benchmark* dari literatur |
| Tabel 4.3, Gambar 4.2, Gambar 4.3 (*macro-AUC* seluruh set) | `results/step8/per_set.csv`, `ci95.csv`, `diff_vs_12leads.csv` |
| Tabel 4.4, Gambar 4.4 (per set dan per kelas) | `results/step8/per_set.csv` |
| Tabel 4.5, Gambar 4.5, Tabel C.3 (selisih per kelas) | `results/step8/diff_vs_12leads.csv` |
| Tabel 4.6, Gambar 4.6 (lokasi infark) | `results/step8/mi_location.csv` |
| Tabel 4.7 (harapan sebelum *fold* 10) | `results/step8/diff_vs_12leads.csv` |
| Tabel 4.8, Gambar 4.7 (*fold* 9 dan *fold* 10) | `results/step7/step7_epochs.csv` (*epoch* 30), `results/step8/per_set.csv` |
| Tabel C.1, Tabel C.2 (AUC dan F1 per kelas) | `results/step8/per_set.csv`, `ci95.csv` |
| Perbandingan tambahan di Bab 4 (mis. I+II+V2 dikurangi I+II) | `results/step8/bootstrap.npz` |

## Demo

`demo/` berisi halaman demo untuk sidang (Buku TA, Lampiran D; slide 32): satu rekaman *fold* 10, model 12 *lead* dibandingkan
satu set *reduced-lead* atau *single-lead* (bawaan I+II+V2), dengan *threshold* dari *fold* 9 dan label sebenarnya. Demo memakai satu model per set (*seed* 1)
dan berjalan di laptop tanpa internet. Cara memakai saat sidang: `demo/RUN_SHEET.md`; isi setiap berkas: `demo/README.md`.

- Ke-20 rekaman dipilih dengan aturan tetap yang tertulis di `demo/build_data.py`: rekaman satu label, empat kasus per kelas
  (kedua model tepat, hanya 12 *lead* tepat, keduanya keliru, hanya I+II+V2 tepat). Rekaman ada di `demo/records/` dalam struktur
  folder PhysioNet; `demo/records/SHA256SUMS_demo.txt` adalah 40 baris dari `SHA256SUMS.txt` resmi PTB-XL 1.0.3.
- 17 model *seed* 1 tidak ada di repositori. Untuk mode langsung, salin `<set>_seed1.keras` dari `ECG-Thesis-v2/step7/models/`
  ke `demo/models/`, lalu jalankan `python demo/server.py` dengan TensorFlow 2.21.0.
- Saat dimulai, `demo/check_live.py` membandingkan prediksi langsung dengan prediksi tersimpan di `results/step8/test_preds/` untuk
  20 rekaman x 17 set. Batasnya 0,001 untuk setiap pasangan; hasil terakhir: selisih terbesar 0,00063, dan 0 dari 1.700 keputusan
  berpindah sisi *threshold*. Jika tidak lulus, atau model tidak ada, halaman memakai prediksi tersimpan dan menyebutkan alasannya.
- Tanpa server, `demo/index.html` dapat dibuka langsung di peramban (mode hasil tersimpan).
- Demo adalah contoh per rekaman, bukan bukti; hasil penelitian adalah angka di atas dan di Bab 4.

## Versi perangkat lunak

Di Colab (31 Oktober 2026) hanya dua versi yang tercatat: TensorFlow 2.21.0 (`results/step7/config.json`) dan Keras 3.13.2 (di dalam berkas model `.keras`).
Paket lain adalah bawaan Colab pada tanggal tersebut, ditambah `pip install wfdb` tanpa versi tetap.
`requirements.txt` berisi versi yang diperiksa pada komputer lokal penulis untuk memuat ulang model dan membaca hasil
(TensorFlow sama, 2.21.0).

## Sitasi data

Wagner, P., Strodthoff, N., Bousseljot, R.-D., Kreiseler, D., Lunze, F. I., Samek, W., & Schaeffter, T. (2020).
PTB-XL, a large publicly available electrocardiography dataset. *Scientific Data*, 7, 154. https://doi.org/10.1038/s41597-020-0495-6

Wagner, P., Strodthoff, N., Bousseljot, R.-D., Samek, W., & Schaeffter, T. (2022). PTB-XL, a large publicly available
electrocardiography dataset (version 1.0.3). PhysioNet. https://doi.org/10.13026/kfzx-aw45

Goldberger, A. L., et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. *Circulation*, 101(23), e215-e220.
