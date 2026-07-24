# RAG over Indonesian News (Kompas.com)

Proyek Retrieval-Augmented Generation (RAG) untuk tugas mata kuliah Information Retrieval,
Universitas Gadjah Mada. Dikerjakan oleh kelompok yang terdiri dari 3 anggota. Sistem ini
membangun pipeline retrieval + generation di atas korpus berita Kompas.com, lalu membandingkan
kualitas jawabannya dengan LLM baseline tanpa retrieval.

## Arsitektur Pipeline

1. **Scraping** — mengambil seluruh artikel Kompas.com yang terbit pada periode 10 Agustus –
   26 September 2025, lintas kategori (politik, olahraga, hiburan, teknologi, gaya hidup, dll).
   Setelah filtering, terkumpul **3.249 artikel**.
2. **Chunking** — tiap artikel dipecah menjadi potongan ±256 karakter dengan overlap 64 karakter,
   supaya kalimat di batas potongan tidak terpotong kasar. Menghasilkan **37.741 chunk**.
3. **Embedding** — tiap chunk di-embed dengan `intfloat/multilingual-e5-base` (768 dimensi),
   model multilingual yang cocok untuk teks Bahasa Indonesia.
4. **Indexing** — vektor dinormalisasi L2 lalu disimpan di index FAISS `IndexFlatIP` (brute-force,
   inner product ekuivalen cosine similarity karena vektor sudah dinormalisasi).
5. **Retrieval** — query di-embed dengan format yang sama, lalu diambil **top-5 chunk** paling
   mirip dari index.
6. **Generation** — dari top-5 hasil retrieval, **3 chunk teratas** dipakai sebagai konteks dan
   dikirim ke `Qwen2.5-7B-Instruct` bersama prompt yang ketat: model hanya boleh menjawab
   berdasarkan konteks yang diberikan, dan wajib jujur mengatakan "tidak tahu" kalau informasinya
   tidak ada di konteks.

## Temuan Utama: RAG vs Baseline

Sistem RAG dibandingkan dengan baseline (LLM yang sama, tanpa retrieval, hanya diberi query).
Polanya konsisten: RAG grounded pada dokumen, baseline sering berhalusinasi dengan percaya diri.

**Contoh 1 — tanggal penetapan Ramadan oleh Muhammadiyah**

- RAG (menggunakan chunk dari artikel resmi Muhammadiyah): menjawab 1 Ramadan 1447 H jatuh
  18 Februari 2026, berdasarkan metode hisab hakiki kontemporer — sesuai isi artikel.
- Baseline (tanpa retrieval): menjawab tanggal dan tahun yang salah, serta salah menyebut metode
  penetapannya (rukyat, padahal artikel menyebut hisab).

**Contoh 2 — lokasi dan tanggal ajang balap ARRC Mandalika 2025**

- RAG: menjawab benar — Sirkuit Mandalika, Lombok, NTB, 29–31 Agustus 2025, sesuai isi artikel
  yang diretrieve.
- Baseline: lokasi benar, tapi tanggal ngarang (menyebut 1–3 Desember 2025) — hasil tebakan dari
  pengetahuan umum model, bukan dari korpus.

Pola yang sama juga muncul di kasus lain (lokasi cabang restoran, kronologi sebuah insiden
kampus): ketika informasi memang ada di korpus, RAG menjawab akurat dan bisa ditelusuri balik ke
`doc_id` dan `chunk_index` sumbernya. Ketika informasi tidak ada di korpus, RAG memilih jujur
bilang tidak tahu — sementara baseline tetap mengarang jawaban yang terdengar meyakinkan tapi
salah.

## Keterbatasan

- Retrieval saat ini mengambil top-k secara tetap (top-5, lalu top-3 sebagai konteks) tanpa
  similarity score threshold. Chunk yang sebenarnya tidak relevan tetap ikut masuk sebagai
  konteks kalau kebetulan skornya tertinggi di antara kandidat yang ada. Reranking dan score
  cutoff adalah langkah lanjutan yang bisa memperbaiki presisi retrieval.

## Cara Menjalankan

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
2. Siapkan data mentah (CSV hasil scraping Kompas.com, kolom `id`, `url`, `title`, `contents`,
   `published_time`) — **tidak disertakan di repo ini** karena merupakan data scraping yang tidak
   diredistribusi. Ganti path CSV di notebook sesuai lokasi data Anda.
3. Jalankan `rag_indonesian_news.ipynb` dari atas ke bawah: instalasi → load data → chunking →
   embedding → build index FAISS → load model generation → RAG → evaluasi.

Index FAISS, vektor embedding, dan file data mentah tidak disertakan di repo (lihat
`.gitignore`) — semuanya bisa dibangun ulang dari data sumber dengan menjalankan notebook.
