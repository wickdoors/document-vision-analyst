# Asisten Analisis Dokumen Multimodal Berbasis Generative AI

**Topik Capstone Project:** Analisis Foto Dokumen Umum Campuran (Struk/Nota, Formulir/Surat, Catatan/Tabel, Label Produk)  
**Stack Utama:** Python, Google GenAI SDK (`google-genai`), Pydantic, `ipywidgets`, Google Colab

## 1. Ringkasan Masalah & Solusi
Pengguna sering berhadapan dengan foto dokumen fisik campuran (struk/nota, formulir, catatan/tabel) dengan pencahayaan kurang, posisi miring, atau bagian buram/terpotong. Membaca atau meringkas dokumen secara manual memakan waktu, sementara pemanggilan LLM langsung tanpa struktur berisiko menebak angka/teks yang tidak terbaca.

Solusi ini mengimplementasikan **3-Stage Multimodal Document Analysis Pipeline** (`Extract -> Validate & Fallback -> Synthesize`) yang terintegrasi dengan antarmuka chat interaktif di Google Colab (`chatbox_document_analyst.ipynb`) serta modul skrip Python (`app.py`, `evaluate.py`).

## 2. Integrasi Teknik Lanjutan (Modul 3 – Modul 9)
- **Multimodal Vision Understanding (Modul 9):** Membaca input gambar dokumen secara langsung, melakukan observasi kondisi visual (kejelasan, kemiringan, blur, terpotong), dan mengekstrak atribut kunci.
- **Prompt Chaining (Modul 6):** Memecah pemrosesan menjadi tiga tahap berurutan agar setiap tahap memiliki tanggung jawab jelas, tervalidasi, dan mudah ditelusuri.
- **Few-Shot In-Context Learning (Modul 3):** Menyertakan beberapa contoh keluaran terstruktur lintas jenis dokumen—termasuk kasus dokumen buram/terpotong—agar format JSON konsisten dan tidak mengarang data yang hilang.
- **Persona & Constraint Prompting (Modul 5):** Memisahkan instruksi sistem *Document Vision Extractor* (ketat pada fakta visual & anti-tebak) dengan *Document Analyst* (ringkas, terstruktur, dan berbasis bukti).

## 3. Kerangka Evaluasi, Keamanan, Etika, & Biaya (Modul 10 – Modul 13)
- **Evaluasi Sistematis (Modul 10):** Mencatat latensi (`latency_sec`), total token (`total_tokens`), status *fallback*, serta menyediakan skrip A/B testing (`evaluate.py`) untuk membandingkan *baseline zero-shot* dengan *pipeline* terstruktur pada sampel uji.
- **Keamanan Berlapis / Defense-in-Depth (Modul 11):** Memperlakukan isi dokumen sebagai data tidak tepercaya, memisahkan blok `<EXTRACTED_DOCUMENT_DATA>` dan `<USER_REQUEST>` untuk mitigasi *indirect prompt injection*, memvalidasi skema keluaran dengan Pydantic, serta menyediakan jalur *fallback* bila *parsing* gagal.
- **Responsible AI & Privasi (Modul 12):** Mencatat bagian buram/hilang ke `unclear_or_missing` alih-alih mengarang jawaban, menyarankan verifikasi manual pada bagian ragu/krusial, serta menerapkan anonimisasi data pribadi (nama, identitas, kontak, rekening) pada data uji dan log sesuai prinsip privasi & UU PDP.
- **Tata Kelola & Estimasi Biaya (Modul 13):** Menyimpan versi *prompt* di folder `prompts/`, menghitung rata-rata token per permintaan untuk proyeksi biaya per 1.000 dokumen, dan menggunakan `gemini-3.5-flash-lite` sebagai pilihan seimbang antara kualitas dan biaya.

## 4. Cara Menjalankan
1. Buka `chatbox_document_analyst.ipynb` di Google Colab.
2. Simpan API key di **Colab Secrets** dengan nama `GEMINI_API_KEY` dan aktifkan akses notebook.
3. Jalankan seluruh sel, unggah foto dokumen, lalu klik **Analisis**.