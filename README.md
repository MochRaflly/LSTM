# Sistem Klasifikasi Kain (CNN + Flask)

Sistem ini mengklasifikasikan gambar kain menjadi 3 kategori: **Polyester**, **Denim**, dan **Batik**.

## Persiapan
1.  **Instalasi Library**
    Buka terminal dan jalankan:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Siapkan Dataset**
    Anda **WAJIB** mengisi folder dataset dengan gambar kain yang sesuai sebelum melakukan training.
    Masukkan gambar ke dalam folder berikut:
    - `dataset_kain/train/polyester/` (masukkan gambar polyester)
    - `dataset_kain/train/denim/` (masukkan gambar denim)
    - `dataset_kain/train/batik/` (masukkan gambar batik)

    *Disarankan minimal 20-50 gambar per kelas untuk hasil yang lumayan.*

## Langkah Pemakaian

### 1. Training Model
Setelah dataset siap, latih model dengan menjalankan:
```bash
python train.py
```
Proses ini akan menghasilkan file `model_kain.h5`.

### 2. Jalankan Website
Setelah model terbentuk, jalankan aplikasi web:
```bash
python app.py
```
Buka browser dan akses alamat yang muncul (biasanya `http://127.0.0.1:5000`).

### 3. Uji Coba
- Buka halaman web.
- Upload gambar kain.
- Klik "Analisis Gambar".
- Hasil prediksi akan muncul.

## Troubleshooting
- **Error "Model not found"**: Pastikan Anda sudah menjalankan `python train.py` dan file `model_kain.h5` sudah terbentuk.
- **Error "Folder dataset tidak ditemukan"**: Pastikan Anda sudah membuat folder sesuai struktur di atas dan mengisinya dengan gambar.
