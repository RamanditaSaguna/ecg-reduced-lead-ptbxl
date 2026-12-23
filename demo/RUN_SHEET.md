# Lembar jalan demo sidang (satu halaman)

Demo ini disiapkan untuk **laptop Mac ini saja** (model dan Python dengan TensorFlow 2.21.0 sudah ada di sini). Tidak perlu internet.

## Sebelum sidang (5 menit)
1. Buka folder `demo/v3` di Finder, klik dua kali **Mulai Demo.command**.
   Jika macOS bertanya "apakah Anda yakin membuka", pilih **Buka**.
2. Jendela Terminal terbuka dan menulis jalur Python serta versi TensorFlow. Browser terbuka sendiri.
3. Tunggu sekitar 10 detik. Kotak di kanan atas berubah dari **Memeriksa model…** menjadi **Mode: langsung** (biru).
4. Biarkan jendela Terminal tetap terbuka selama demo.

## Saat demo (klik)
1. Tab **12 lead vs set lain**, rekaman **ecg_id 9** (kasus a): kedua model tepat.
2. Pilih **ecg_id 430** (kasus b, label MI): 12 *lead* tepat; I+II+V2 menambah HYP yang keliru.
3. Pilih **ecg_id 75** (kasus d, label NORM): kebalikannya, I+II+V2 tepat dan 12 *lead* keliru.
4. Opsional: tab **Semua 17 set** untuk ecg_id 430, lalu tunjuk baris I+II dan baris *single-lead*.

## Yang diucapkan (60-90 detik)
"Ini demo kecil dari model yang sama dengan di buku. Satu rekaman ECG dari *fold* 10, yaitu data uji yang dibuka satu kali.
Di kiri, model 12 *lead*; di kanan, model yang hanya memakai I, II, dan V2. Garis biru pada sinyal adalah *lead* yang dipakai model kanan.
Setiap batang adalah probabilitas satu kelas; garis tegak adalah *threshold* dari *fold* 9, jadi di atas garis berarti positif.
Rekaman 9: keduanya tepat. Rekaman 430: 12 *lead* tepat, tetapi I+II+V2 menambah HYP yang salah, sesuai temuan buku bahwa, di antara lima kelas, selisih I+II+V2 terhadap 12 *lead* hanya terbukti pada HYP.
Rekaman 75: justru I+II+V2 yang tepat. Jadi ini contoh per rekaman, bukan bukti; bukti ada di Bab 4 dengan 2.158 rekaman dan lima *seed*.
Rekaman di sini dipilih dengan aturan tetap, termasuk kasus yang keliru. Ini penelitian, bukan alat diagnosis."

## Jika ada masalah
| Yang terlihat | Tindakan |
|---|---|
| Kotak kanan atas: **Mode: hasil tersimpan** dengan alasan | Lanjutkan. Katakan: "yang tampil adalah hasil evaluasi *fold* 10 itu sendiri, yang tersimpan." |
| Terminal menulis **Port 8765 dipakai program lain** | Tutup program itu, atau klik dua kali `index.html` (mode hasil tersimpan). |
| Terminal menulis **Demo sudah berjalan** | Tidak apa-apa; browser dibuka ke demo yang sudah berjalan. |
| Browser tidak terbuka | Buka sendiri: `http://127.0.0.1:8765/index.html` |
| Laptop atau demo gagal total | Kembali ke slide; tunjukkan slide demo (gambar layar) di bagian lampiran *deck*. |

## Menghentikan demo
Di jendela Terminal tekan **Control+C**, atau tutup jendela Terminal. Server hanya mendengarkan di laptop ini (127.0.0.1).
