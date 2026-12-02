# Panduan: unggah kode ke GitHub (link koding) — versi cmd

Hasil akhir: sebuah alamat seperti `https://github.com/USERNAME/NAMA-REPO` yang bisa dibuka dosenmu. Itulah **link koding**.
Istilahnya: tempat penyimpanan kode di GitHub disebut **repository** (repo). Mengunggahnya disebut **push**.

Perintah di bawah untuk **Command Prompt (cmd)**, dijalankan di folder proyek (yang berisi `config.py`).

## Langkah 0 — Sekali saja: akun dan Git
1. Buat akun di https://github.com/signup (kalau belum punya).
2. Pasang **Git for Windows** dari https://git-scm.com/download/win (pilihan default semuanya, klik Next sampai selesai).
3. **Tutup lalu buka lagi terminal VS Code**, kemudian cek:
   ```bat
   git --version
   ```
   Harus muncul angka versi. Kalau `'git' is not recognized`, terminal belum dibuka ulang atau Git belum terpasang.

## Langkah 1 — Siapkan isi proyek
1. Ekstrak `paket_github.zip` ke **folder proyek** (sejajar dengan `config.py`). Akan muncul dua berkas: `.gitignore` dan `README.md`.
   `.gitignore` memberi tahu Git berkas mana yang **tidak** diunggah: `.venv`, cache Python, dan data MVTec.
2. Cek ukuran model:
   ```bat
   dir hasil\model.joblib
   ```
   GitHub **menolak** berkas di atas **100 MB**, dan memberi peringatan di atas 50 MB. Pada uji saya, model dengan pengaturan standar
   berukuran sekitar **104 MB** (sedikit di atas batas), jadi kemungkinan besar modelmu juga perlu dikompres. Kompresi tidak mengubah
   hasil prediksi: pada uji saya ukurannya turun menjadi sekitar **30 MB** dengan skor yang identik.
   ```bat
   python -c "import joblib; b=joblib.load('hasil/model.joblib'); joblib.dump(b,'hasil/model.joblib',compress=3)"
   dir hasil\model.joblib
   ```
   Ukuran akhir sebaiknya di bawah 100 MB. Kalau kamu menjalankan ulang `02_latih_evaluasi.py` nanti, ulangi perintah kompres ini sebelum `git push`.
3. Buka `README.md` di VS Code. Biarkan `[ISI LINK DASHBOARD]` dulu, dan ganti `USERNAME/NAMA-REPO` setelah repo dibuat (Langkah 2).

## Langkah 2 — Buat repo kosong di GitHub
1. Login ke GitHub, klik tanda **+** di kanan atas, pilih **New repository**.
2. **Repository name:** mis. `mat3-inspeksi-goresan-logam` (tanpa spasi).
3. Pilih **Public** supaya dosen bisa membuka tanpa undangan.
4. **Jangan centang** "Add a README", ".gitignore", maupun "license" (sudah kamu siapkan sendiri).
5. Klik **Create repository**. Salin alamat HTTPS-nya, bentuknya `https://github.com/USERNAME/NAMA-REPO.git`.

Tips privasi: alamat email yang kamu pakai di langkah berikut akan tampil publik di riwayat commit. Di GitHub:
*Settings → Emails → centang "Keep my email addresses private"*, lalu pakai alamat `...@users.noreply.github.com` yang disediakan di halaman itu.

## Langkah 3 — Unggah (push)
Di cmd, di folder proyek, jalankan **satu per satu**:
```bat
git init
git config user.name "Angger Bima Wicaksono"
git config user.email "EMAIL-ATAU-NOREPLY-GITHUB-KAMU"
git add .
git status
```
Baca hasil `git status`. Daftar berkas hijau harus berisi kode, `README.md`, dan `hasil\model.joblib`. **Tidak boleh** ada `.venv`,
`__pycache__`, `dummy_mvtec`, atau `metal_nut`. Kalau ada, hentikan dan kirim hasilnya ke saya.

Lanjutkan:
```bat
git commit -m "Proyek Mat3: inspeksi goresan logam (Canny, HOG, SVM)"
git branch -M main
git remote add origin https://github.com/USERNAME/NAMA-REPO.git
git push -u origin main
```
Ganti `USERNAME/NAMA-REPO` dengan alamat repo-mu. Saat `git push`, jendela browser akan terbuka untuk login GitHub; setujui saja.
Proses selesai kalau tertulis `branch 'main' set up to track ...`.

## Langkah 4 — Pastikan berhasil
1. Muat ulang halaman repo di GitHub. Kamu harus melihat berkas-berkasnya dan `README.md` tampil di bawah daftar berkas.
2. Buka folder `hasil` dan pastikan `model.joblib` ada.
3. Salin alamat repo (`https://github.com/USERNAME/NAMA-REPO`), lalu buka di **jendela penyamaran/incognito** untuk memastikan orang lain bisa membukanya.
4. Alamat itu adalah **link koding**. Tulis di poster dan di formulir pengumpulan.

## Kalau kode berubah lagi
```bat
git add .
git commit -m "Jelaskan perubahan singkat"
git push
```

## Kalau ada masalah
| Pesan / gejala | Penyebab dan solusi |
|---|---|
| `'git' is not recognized` | Git belum terpasang, atau terminal belum dibuka ulang setelah pemasangan |
| `Author identity unknown` / `Please tell me who you are` | Jalankan dua perintah `git config user.name` dan `user.email` di Langkah 3 |
| `fatal: not a git repository` | Kamu tidak di folder proyek atau belum menjalankan `git init`. Cek `dir config.py` |
| `remote origin already exists` | `git remote set-url origin https://github.com/USERNAME/NAMA-REPO.git` |
| `rejected ... fetch first` / `non-fast-forward` | Repo dibuat dengan README. Jalankan `git pull origin main --allow-unrelated-histories`, lalu `git push` |
| `file is 1xx MB; this exceeds GitHub's file size limit of 100 MB` | Model terlalu besar. Kompres (Langkah 1), lalu `git rm --cached hasil/model.joblib`, `git add .`, `git commit --amend --no-edit`, `git push` |
| `Authentication failed` / diminta password | GitHub tidak menerima password biasa. Login lewat jendela browser yang terbuka saat `git push` |
| Error aneh soal `.git`, atau OneDrive sibuk menyinkronkan | Folder proyek di OneDrive. Salin keluar (di bawah) lalu ulangi dari `git init` di sana |
| `.venv` ikut terdaftar di `git status` | `.gitignore` tidak ada di folder proyek atau namanya salah. Cek `dir /a .gitignore` |

**Menyalin proyek keluar dari OneDrive** (opsional, kalau Git bermasalah). Ganti path sumber dengan folder proyekmu:
```bat
robocopy "C:\...\mat3_goresan_logamm\mat3_goresan_logamm" C:\proyek\mat3 /E /XD .venv __pycache__ dummy_mvtec
cd /d C:\proyek\mat3
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```
Kode keluaran `robocopy` 0–7 berarti sukses. Setelah itu lanjutkan Langkah 3 dari folder `C:\proyek\mat3`.

## Alternatif tanpa Git (hanya kalau Git bermasalah)
Di halaman repo, klik **Add file → Upload files**, lalu seret berkas-berkas proyek. Batasnya **25 MB per berkas**, jadi
`model.joblib` tidak akan bisa diunggah lewat cara ini kalau ukurannya lebih besar. Dashboard online nanti butuh model itu, jadi cara Git lebih disarankan.
