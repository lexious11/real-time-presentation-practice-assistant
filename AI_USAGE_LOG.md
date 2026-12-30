# AI Usage Log

Log ini merangkum penggunaan AI yang relevan selama pengembangan project. Lengkapi kolom **Student Verification** sendiri berdasarkan pekerjaan dan pengujian yang benar-benar dilakukan. Jangan mengisi klaim yang belum diverifikasi.

| No. | AI Tool | Purpose | Prompt/Instruction Summary | Output Used | Student Verification |
|---|---|---|---|---|---|
| 1 | Claude (Sonnet 5.5) | Brainstorming topik dan target user | Meminta ide final project real-time ASR dan alternatif topik yang lebih realistis untuk dibangun | Digunakan sebagai bahan pertimbangan; topik latihan presentasi dipilih oleh mahasiswa | **[Isi sendiri]** Jelaskan alasan pemilihan topik dan target user yang diputuskan. |
| 2 | Claude (Sonnet 5.5) | Kerangka kode awal | Meminta rancangan audio streaming, VAD, inference Whisper lokal, partial/final transcription, GUI, dan evaluasi WER | Kerangka awal engine, analisis, GUI, dan evaluasi digunakan lalu dikembangkan dan diuji | **[Isi sendiri]** Jelaskan pengujian nyata, bug yang ditemukan, serta perubahan yang kamu lakukan. |
| 3 | Claude (Sonnet 5.5) | Unit test logika streaming | Meminta bantuan merancang pengujian segmentasi VAD, partial/final, dan latency dengan backend tiruan | Test pada folder `tests/` | **[Isi sendiri]** Catat perintah dan hasil test yang benar-benar kamu jalankan serta perubahan test yang kamu buat. |
| 4 | Claude (Sonnet 5.5) | Skrip evaluasi dan analisis hasil | Meminta bantuan untuk `evaluate.py`, `record.py`, `snr.py`, serta interpretasi `results.csv`, event log, dan error | Skrip digunakan; interpretasi hasil diperiksa kembali terhadap data eksperimen | **[Isi sendiri]** Sebutkan rekaman yang kamu buat, perintah evaluasi yang dijalankan, dan hasil yang kamu hitung atau koreksi sendiri. |
| 5 | Claude (Sonnet 5.5) | Naskah bacaan untuk data uji | Meminta tiga naskah bacaan Bahasa Indonesia untuk sampel baseline | Naskah digunakan sebagai materi bacaan dan referensi evaluasi | **[Isi sendiri]** Konfirmasi bahwa kamu membaca rekaman sendiri dan memeriksa kesesuaian transkrip referensi. |
| 6 | Claude (Sonnet 5.5) | Redesign UI dan live feedback | Meminta tema terang, panel kecepatan/kata pengisi/jeda, serta transkrip berwarna pada `app.py`, `live_feedback.py`, dan `ui_theme.py` | Kode UI dan feedback digunakan; `asr_engine.py` tidak diubah dalam pekerjaan redesign ini | **[Isi sendiri]** Jelaskan pengujian pada laptop/mikrofonmu, masalah yang ditemukan, dan keputusan terkait ambang kecepatan. |

Catatan: log ini bukan pengganti verifikasi mahasiswa. Revisi isian agar sesuai dengan penggunaan AI yang benar-benar terjadi selama project.
