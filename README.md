# RAG AI Knowledge Assistant

Aplikasi asisten pengetahuan AI berbasis arsitektur **Transformer & Retrieval-Augmented Generation (RAG)** dengan pola **Decoupled Architecture** (`Static Frontend SPA` + `Python FastAPI Backend` + `Qdrant HNSW Vector Database`).

## Fitur Utama

- **Offline Indexing Multi-Format (`POST /api/documents/upload`)**: Ekstraksi teks dari **PDF** (`pypdf`), **DOCX** (`python-docx`), **TXT**, dan **MD** dengan pelestarian metadata halaman/bagian serta **Semantic/Recursive Text Chunking** (200–500 kata, *overlap* 15%).
- **Dense Retrieval HNSW (`O(log N)`)**: Menggunakan **Qdrant** (Qdrant Cloud maupun Qdrant lokal persisten) dengan metrik **Cosine Similarity** dan parameter indeks graf **HNSW** (`m=16`, `ef_construct=100`) untuk penarikan Top-15 kandidat.
- **Cross-Encoder Reranking**: Penyaringan ulang kandidat pasangan `(query, chunk)` dalam rentang skor `0.00 – 1.00`, menyaring kandidat yang lolos *threshold* (default `0.65`), dan meneruskan 3–5 referensi terbaik.
- **Decoder-Only Synthesis & Strict Context Guardrail (`POST /api/chat` SSE)**: Streaming *Server-Sent Events (SSE)* real-time menggunakan **Google Gemini API (`gemini-2.5-flash`)** dengan *Strict Context Mode* (anti-halusinasi) dan sitasi interaktif `[1]`, `[2]`, `[3]`. Tersedia pula *fallback* sintesis ekstraktif lokal terverifikasi apabila `GEMINI_API_KEY` belum diisi.
- **Manajemen Dokumen & Pratinjau (`GET / POST / DELETE /api/documents`)**: Daftar dokumen terindeks, pratinjau segmen teks, unduh berkas asli, *re-indexing*, dan penghapusan vektor per `document_id`.
- **Inspektor RAG & Query Caching**: Telemetri latensi HNSW & Reranker, perbandingan peringkat *Initial Rank → Final Rank*, serta *TTL+LRU query caching*.
- **Unggah Banyak Dokumen**: Pilih atau seret beberapa file PDF, DOCX, TXT, dan MD; setiap file diproses berurutan dan kegagalan satu file tidak membatalkan file lainnya.
- **Riwayat Chat Persisten**: Sesi dan pesan disimpan di `storage/chat_sessions.json`, tetap tersedia setelah aplikasi dimulai ulang, dan dapat dihapus satu per satu dari daftar sesi.
- **Proteksi Operasi Admin**: Pada mode produksi, unggah/hapus/re-index dokumen memerlukan `ADMIN_API_KEY`; riwayat sesi dipisahkan berdasarkan browser dan batas unggah default 20 MB.

## Struktur Proyek

```text
├── app/
│   ├── core/config.py              # Konfigurasi environment & parameter RAG
│   ├── models/schemas.py           # Skema Pydantic request/response
│   ├── services/
│   │   ├── cache.py                # TTL + LRU cache kueri & embedding
│   │   ├── chat_history.py         # Penyimpanan riwayat sesi chat persisten
│   │   ├── generator.py            # Gemini 2.5 Flash SSE + Strict Context Guardrail
│   │   ├── ingestor.py             # Ekstraktor PDF/DOCX/TXT/MD, Chunker, Bi-Encoder
│   │   ├── reranker.py             # Cross-Encoder Reranking & threshold filtering
│   │   ├── retriever.py            # Dense Retrieval Top-K
│   │   ├── sample_data.py          # Dokumen contoh bawaan untuk uji cepat
│   │   ├── storage.py              # Penyimpanan file lokal + opsional Supabase Storage
│   │   └── vector_store.py         # Qdrant HNSW (Cloud / Local Persistent)
│   └── main.py                     # FastAPI entry point & CORS middleware
├── frontend/
│   └── index.html                  # Antarmuka SPA (Tailwind CSS + Vanilla JS + SSE)
├── tests/
│   └── test_rag_pipeline.py        # Pengujian unit & integrasi end-to-end
├── .env.example
├── Dockerfile                      # Siap deploy ke Hugging Face Spaces / Render
├── requirements.txt                # Dependensi utama ringan
└── requirements-ml.txt             # Tambahan PyTorch + SentenceTransformers (BAAI/bge-m3)
```

## Menjalankan Secara Lokal di Windows (PowerShell)

1. Buat environment Python Windows dan pasang dependensi:
   ```powershell
   py -3.12 -m venv .venv-win
   .\.venv-win\Scripts\python.exe -m pip install -r requirements.txt
   ```
2. Salin `.env.example` menjadi `.env` bila belum ada. Isi `GEMINI_API_KEY`; `QDRANT_URL` dan `QDRANT_API_KEY` bersifat opsional (tanpa kredensial cloud, aplikasi memakai Qdrant lokal di `storage/qdrant_data`).
3. Jalankan server dari PowerShell:
   ```powershell
   .\run_app.ps1
   ```
4. Buka `http://localhost:8000`.

Workspace VS Code mengatur terminal baru ke PowerShell dan interpreter ke `.venv-win`. Riwayat chat disimpan di disk dan hanya dihapus melalui tombol hapus pada sesi terkait.

## Menjalankan Pengujian

```powershell
.\.venv-win\Scripts\python.exe -m pytest -v
```

## Persiapan Deployment Publik

Dockerfile menjalankan frontend dan API pada origin yang sama, sehingga satu layanan Docker cukup untuk deployment. Sebelum membuka layanan:

1. Konfigurasikan secrets melalui dashboard hosting, bukan di Git atau file contoh: `GEMINI_API_KEY` dan `ADMIN_API_KEY` (nilai acak panjang).
2. Set `ENVIRONMENT=production`, `CORS_ORIGINS` ke origin frontend yang diizinkan, dan pilih backend vektor (`QDRANT_URL`/`QDRANT_API_KEY` untuk Qdrant Cloud atau Qdrant lokal).
3. Pasang disk persisten ke `/app/storage`; dokumen, indeks Qdrant lokal, metadata, dan riwayat sesi disimpan di sana. Tanpa disk persisten, data lokal dapat hilang saat platform mengganti container.
4. Arahkan DNS domain ke hosting dan aktifkan HTTPS menggunakan fitur domain/TLS dari provider.
5. Setelah aplikasi aktif, masukkan `ADMIN_API_KEY` di **Konfigurasi Backend API** pada browser admin. Endpoint chat tetap publik; unggah, hapus, re-index, dan seed dokumen memerlukan kunci tersebut.

Dokumen yang diindeks dan dijadikan basis pengetahuan dapat dilihat/dikutip oleh publik, jadi jangan unggah materi privat. Riwayat chat dipisahkan per browser, bukan akun pengguna. Terapkan rate limit untuk endpoint chat pada provider/proxy agar API Gemini tidak disalahgunakan. Deployment domain belum dilakukan karena provider, domain, dan akses DNS belum diberikan.
