"""Built-in sample knowledge base documents for immediate end-to-end verification."""

SAMPLE_DOCUMENTS: list[tuple[str, bytes]] = [
    (
        "Arsitektur_Transformer_RAG.md",
        """# Arsitektur Transformer dan Retrieval-Augmented Generation (RAG)

## 1. Mekanisme Self-Attention & FlashAttention
Arsitektur Transformer menggantikan pemrosesan berurutan pada RNN dan LSTM dengan paralelisme penuh melalui mekanisme Scaled Dot-Product Attention dan Multi-Head Attention. Setiap token diproyeksikan menjadi vektor Query (Q), Key (K), dan Value (V) di berbagai sub-ruang secara paralel guna menangkap relasi sintaksis maupun semantik jarak jauh di dalam dokumen.

Pada pemrosesan konteks panjang, matriks atensi standar membutuhkan memori kuadratik O(n^2). Untuk mengatasi bottleneck memori HBM (High Bandwidth Memory) pada GPU, sistem modern menggunakan teknik FlashAttention yang membagi matriks Q, K, V menjadi blok kecil dan menghitung operasi softmax secara bertahap langsung di SRAM berkecepatan tinggi tanpa menulis ulang matriks atensi besar ke HBM.

## 2. Offline Indexing & Chunking Semantik
Sebelum kueri pengguna masuk, dokumen referensi diproses secara offline melalui tahap ekstraksi teks multi-format (PDF, DOCX, TXT, MD) sambil mempertahankan metadata nomor halaman atau bagian. Dokumen kemudian dipecah menggunakan Semantic/Recursive Text Chunking berukuran 200 hingga 500 kata dengan overlap 15 persen agar konteks antar-kalimat pada batas potongan tidak terputus.

Setiap potongan teks (chunk) diubah menjadi vektor semantik berdimensi tinggi oleh model Bi-Encoder seperti BAAI/bge-m3 (1024 dimensi) atau text-embedding-004 (768 dimensi), lalu disimpan ke dalam Vector Database dengan metrik jarak Cosine Similarity.

## 3. Bi-Encoder Retrieval & Indeks Graf HNSW
Pada tahap Online Query Inference, pertanyaan pengguna diubah menjadi vektor kueri oleh Bi-Encoder secara terpisah dari dokumen. Untuk menelusuri jutaan hingga miliaran vektor secara instan, Vector Database menggunakan struktur graf berlapis HNSW (Hierarchical Navigable Small World) dengan parameter standar m=16 dan ef_construct=100. Struktur graf HNSW memangkas kompleksitas pencarian dari linear O(N) menjadi logaritmik O(log N), sehingga penarikan Top-15 kandidat vektor dapat diselesaikan dalam waktu kurang dari 10 milidetik.

## 4. Cross-Encoder Reranking Presisi Tinggi
Walaupun Bi-Encoder sangat cepat, pemrosesan terpisah antara kueri dan dokumen menyebabkan hilangnya kepekaan relasi kata-per-kata yang halus. Oleh karena itu, tahap kedua menjalankan model Cross-Encoder seperti BAAI/bge-reranker-v2-m3. Model ini menggabungkan kueri dan setiap dokumen kandidat dalam satu jendela konteks tunggal dengan format [CLS] Kueri [SEP] Dokumen [SEP] untuk melakukan Full Cross-Token Attention.

Cross-Encoder menghasilkan skor relevansi presisi tinggi antara 0.00 hingga 1.00. Hanya kandidat yang lolos ambang batas threshold (default 0.65) yang dipertahankan, lalu diambil 3 sampai 5 referensi terbaik untuk diteruskan ke Decoder-Only LLM.
""".encode("utf-8"),
    ),
    (
        "Panduan_Operasional_Sistem.md",
        """# Panduan Operasional Sistem RAG AI Knowledge Assistant

## 1. Alur Generasi Jawaban & Strict Context Mode
Pada tahap ketiga (Generation), kueri pengguna dan 3 hingga 5 potongan konteks terpilih hasil penyaringan ulang Cross-Encoder disuntikkan ke dalam model Decoder-Only LLM seperti Google Gemini 2.5 Flash. Sistem beroperasi dengan Strict Context Mode aktif secara bawaan untuk mencegah halusinasi (anti-hallucination guardrail).

Dalam Strict Context Mode, model LLM diwajibkan menjawab hanya berdasarkan fakta yang tertulis eksplisit di dalam konteks referensi yang lolos threshold, serta wajib menyematkan nomor sitasi langsung seperti [1], [2], dan [3]. Apabila seluruh kandidat dokumen memiliki skor relevansi Cross-Encoder di bawah ambang batas threshold (misalnya < 0.65), sistem secara otomatis menolak menjawab menggunakan pengetahuan eksternal dan meminta pengguna mengunggah dokumen yang relevan.

## 2. Pengelolaan Basis Pengetahuan & Telemetri Inspektor RAG
Pengguna dapat mengunggah dokumen baru berformat PDF, DOCX, TXT, atau MD melalui panel Basis Pengetahuan di sisi kiri. Setiap dokumen yang diindeks menampilkan jumlah chunk vektor yang tersimpan pada indeks Qdrant HNSW, serta mendukung penghapusan seluruh vektor berdasarkan document_id maupun pengindeksan ulang (re-indexing).

Panel Inspektor RAG di sisi kanan menyajikan telemetri real-time untuk setiap kueri, meliputi latensi pencarian vektor HNSW (dalam milidetik), waktu inferensi Cross-Encoder Reranker, jumlah kandidat awal (Top-K=15), jumlah referensi yang lolos ambang batas threshold, serta perbandingan peringkat sebelum dan sesudah reranking (Initial Rank menuju Final Rank).
""".encode("utf-8"),
    ),
    (
        "Kebijakan_Keamanan_Data.md",
        """# Kebijakan Keamanan Data dan Privasi Pengetahuan Internal

## 1. Enkripsi Penyimpanan & Jalur Komunikasi
Seluruh berkas dokumen asli yang disimpan pada Object Storage (seperti Supabase Storage atau Cloudflare R2) maupun indeks vektor di dalam Vector Database dilindungi menggunakan standar enkripsi AES-256 saat tersimpan (at-rest). Seluruh pertukaran data antara antarmuka web statis (Cloudflare Pages) dan layanan backend FastAPI (Hugging Face Spaces) wajib berjalan melalui protokol TLS 1.3 (in-transit) dengan kebijakan CORS yang terkonfigurasi ketat.

## 2. Isolasi Konteks, Guardrail, & Retensi Kueri
Aplikasi menerapkan Strict Context Guardrail pada lapisan orkestrasi API untuk mencegah kebocoran informasi atau halusinasi model generatif. Riwayat percakapan pengguna dan potongan dokumen internal terisolasi per sesi dan tidak pernah digunakan untuk melatih ulang bobot model AI publik. Penghapusan dokumen dari panel Basis Pengetahuan akan menghapus berkas fisik sekaligus seluruh vektor embedding terkait dari koleksi Qdrant secara permanen.
""".encode("utf-8"),
    ),
]
