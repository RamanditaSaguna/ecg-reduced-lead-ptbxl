# Demo halaman untuk sidang (v3)

Satu rekaman ECG dari PTB-XL fold 10, model 12 lead dibandingkan satu set *reduced-lead* atau *single-lead* (bawaan I+II+V2). Penelitian, bukan alat diagnosis.
Cara memakai saat sidang: RUN_SHEET.md.

| Berkas | Isi |
|---|---|
| Mulai Demo.command | Klik dua kali: menjalankan server.py dengan Python yang ber-TensorFlow 2.21.0 |
| server.py | Server lokal (127.0.0.1:8765 saja); menjalankan pemeriksaan, lalu melayani halaman dan /api/predict |
| check_live.py | Pemeriksaan: 20 rekaman x 17 set, prediksi langsung vs prediksi tersimpan step 8, batas 0,001 |
| demo_core.py | Set lead, pembacaan rekaman, scaling, 7 window dengan nilai tertinggi (disalin dari make_step8_nb.py) |
| build_data.py | Membuat data/ dari folder results repositori (aturan pemilihan 20 rekaman ada di sini) |
| index.html, app.js, style.css | Halaman; bekerja juga tanpa server (mode hasil tersimpan) |
| data/ | config.json, records.json, data.js (sinyal + prediksi tersimpan), check_result.json/.js |
| records/ | 20 rekaman PTB-XL 1.0.3 (records100, 100 Hz) dalam struktur folder PhysioNet; SHA256SUMS_demo.txt = 40 baris dari SHA256SUMS.txt resmi |
| fonts/ | Work Sans + OFL.txt (lisensi SIL Open Font License 1.1) |
| models/ | 17 model seed 1 dari Drive ECG-Thesis-v2/step7/models (tidak masuk repositori) |

Membuat ulang data: `python build_data.py --results <folder results repositori>`.
Data: PTB-XL 1.0.3 (P. Wagner dkk., 2020), PhysioNet, CC BY 4.0.
