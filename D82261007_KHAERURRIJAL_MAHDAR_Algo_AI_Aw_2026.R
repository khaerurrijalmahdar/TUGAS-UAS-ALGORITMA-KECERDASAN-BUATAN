# =====================================================================
# Final Assignment - Algoritma Kecerdasan Buatan (S2 Teknik Informatika UNHAS)
# Topik : Logistic Regression dan K-Means Clustering
# Cara  : set working directory ke folder yang berisi
#         dataset_A_logreg.csv dan dataset_B_kmeans.csv, lalu Run/Source.
# Output: tampilan konsol terformat, 4 plot (tampil di RStudio, disimpan ke
#         folder output_plot/ sebagai PNG + 1 file PDF), serta file CSV hasil.
#         Plot: (1) Probabilitas kelulusan per mahasiswa, (2) Hasil K-Means,
#               (3) Task 4: probabilitas Dataset C & mahasiswa yang berubah,
#               (4) Task 4: perbandingan metrik threshold 0.5 vs 0.7.
# Paket : hanya base R (tidak perlu install apa pun).
# =====================================================================

options(width = 100, digits = 4)
warna <- list(hijau = "#2E9E6B", merah = "#D9534F", biru = "#2F6DB5",
              oranye = "#F0A030", abu = "#7F8C8D", gelap = "#2C3E50")
dir_out <- "output_plot"
dir.create(dir_out, showWarnings = FALSE)

# ---------- fungsi bantu tampilan konsol ----------
garis    <- function(k = 74, s = "=") cat(strrep(s, k), "\n", sep = "")
judul    <- function(t) { cat("\n"); garis(); cat("  ", t, "\n", sep = ""); garis() }
subjudul <- function(t) cat("\n--- ", t, " ", strrep("-", max(2, 68 - nchar(t))), "\n", sep = "")
cek      <- function(label, kondisi)
  cat(sprintf("  [%s] %s\n", ifelse(isTRUE(kondisi), "SESUAI", "BEDA  "), label))
fmt      <- function(x) ifelse(is.na(x), "NA", sprintf("%.3f", x))

# =====================================================================
# TASK 1 - LOGISTIC REGRESSION
# =====================================================================
judul("TASK 1 - LOGISTIC REGRESSION (model: z = -6 + 0.1*X1 + 0.05*X2)")

A  <- read.csv("dataset_A_logreg.csv", stringsAsFactors = FALSE)
b0 <- -6; b1 <- 0.1; b2 <- 0.05

A$z <- b0 + b1 * A$X1_JamBelajar + b2 * A$X2_Kehadiran
A$P <- 1 / (1 + exp(-A$z))                       # sigmoid (= plogis(z))
prediksi <- function(p, t) ifelse(p >= t, 1, 0)
A$Pred_0.5 <- prediksi(A$P, 0.5)
A$Pred_0.7 <- prediksi(A$P, 0.7)
A$Berubah  <- A$Pred_0.5 != A$Pred_0.7
lbl <- function(x) ifelse(x == 1, "Lulus", "Tidak lulus")

subjudul("Nilai z, probabilitas, dan prediksi")
tabelA <- data.frame(
  Mhs = A$Mahasiswa, X1 = A$X1_JamBelajar, X2 = A$X2_Kehadiran,
  Aktual = lbl(A$Y_Aktual), z = sprintf("%.2f", A$z), P = sprintf("%.4f", A$P),
  `Pred 0.5` = lbl(A$Pred_0.5), `Pred 0.7` = lbl(A$Pred_0.7),
  Berubah = ifelse(A$Berubah, "<< YA", "-"), check.names = FALSE)
print(tabelA, row.names = FALSE, right = FALSE)

# ---------- evaluasi ----------
evaluasi <- function(aktual, prediksi) {
  cm <- table(Aktual = factor(aktual, levels = c(0, 1)),
              Prediksi = factor(prediksi, levels = c(0, 1)))
  TN <- as.integer(cm["0", "0"]); FP <- as.integer(cm["0", "1"])
  FN <- as.integer(cm["1", "0"]); TP <- as.integer(cm["1", "1"])
  list(cm = cm, TP = TP, TN = TN, FP = FP, FN = FN,
       accuracy  = (TP + TN) / (TP + TN + FP + FN),
       precision = ifelse(TP + FP == 0, NA, TP / (TP + FP)),
       recall    = ifelse(TP + FN == 0, NA, TP / (TP + FN)))
}
cetak_cm <- function(e, t) {
  subjudul(sprintf("Confusion matrix, threshold %.1f", t))
  cat("                    Prediksi 1     Prediksi 0\n")
  cat(sprintf("  Aktual 1          %3d (TP)       %3d (FN)\n", e$TP, e$FN))
  cat(sprintf("  Aktual 0          %3d (FP)       %3d (TN)\n", e$FP, e$TN))
  cat(sprintf("  Accuracy  = (%d + %d) / %d = %.4f  (%.1f%%)\n",
              e$TP, e$TN, e$TP + e$TN + e$FP + e$FN, e$accuracy, 100 * e$accuracy))
  cat(sprintf("  Precision = %s   Recall = %s\n", fmt(e$precision), fmt(e$recall)))
}
e05 <- evaluasi(A$Y_Aktual, A$Pred_0.5); cetak_cm(e05, 0.5)
e07 <- evaluasi(A$Y_Aktual, A$Pred_0.7); cetak_cm(e07, 0.7)

subjudul("Mahasiswa yang berubah prediksi (0.5 -> 0.7)")
cat("  ", paste(A$Mahasiswa[A$Berubah], collapse = ", "), "\n", sep = "")

# ---------- perbandingan dengan perhitungan manual ----------
subjudul("Perbandingan dengan perhitungan manual")
cek("z dan P(M1) = -1.0000 dan 0.2689",
    isTRUE(all.equal(c(A$z[1], round(A$P[1], 4)), c(-1, 0.2689))))
cek("Confusion matrix 0.5: TP=3, FP=3, TN=2, FN=0",
    identical(c(e05$TP, e05$FP, e05$TN, e05$FN), c(3L, 3L, 2L, 0L)))
cek("Accuracy 0.5 = 62.5%", isTRUE(all.equal(e05$accuracy, 0.625)))
cek("Confusion matrix 0.7: TP=3, FP=1, TN=4, FN=0",
    identical(c(e07$TP, e07$FP, e07$TN, e07$FN), c(3L, 1L, 4L, 0L)))
cek("Accuracy 0.7 = 87.5%", isTRUE(all.equal(e07$accuracy, 0.875)))
cek("Prediksi berubah = M2 dan M7",
    identical(A$Mahasiswa[A$Berubah], c("M2", "M7")))

# =====================================================================
# TASK 2 - K-MEANS
# =====================================================================
judul("TASK 2 - K-MEANS CLUSTERING (K = 2, centroid awal (2,1) dan (7,7))")

B <- read.csv("dataset_B_kmeans.csv", stringsAsFactors = FALSE)
X <- as.matrix(B[, c("X1_JamBelajar", "X2_JamPraktikum")])
rownames(X) <- B$Mahasiswa
euclid <- function(p, c) sqrt(sum((p - c)^2))

# ---- Iterasi 1 ----
C1 <- c(2, 1); C2 <- c(7, 7)
d1 <- apply(X, 1, euclid, c = C1); d2 <- apply(X, 1, euclid, c = C2)
cl0 <- ifelse(d1 <= d2, 1, 2)
subjudul("Iterasi 1: jarak ke centroid awal")
print(data.frame(Mhs = B$Mahasiswa, X1 = X[, 1], X2 = X[, 2],
                 `d ke C1` = round(d1, 3), `d ke C2` = round(d2, 3), Cluster = cl0,
                 check.names = FALSE), row.names = FALSE)

# ---- Centroid baru ----
C1b <- colMeans(X[cl0 == 1, , drop = FALSE])
C2b <- colMeans(X[cl0 == 2, , drop = FALSE])
subjudul("Centroid baru (rata-rata anggota)")
cat(sprintf("  C1 baru = (%.3f, %.3f)   anggota: %s\n", C1b[1], C1b[2],
            paste(B$Mahasiswa[cl0 == 1], collapse = ",")))
cat(sprintf("  C2 baru = (%.3f, %.3f)   anggota: %s\n", C2b[1], C2b[2],
            paste(B$Mahasiswa[cl0 == 2], collapse = ",")))

# ---- Iterasi 2 ----
d1b <- apply(X, 1, euclid, c = C1b); d2b <- apply(X, 1, euclid, c = C2b)
cl1 <- ifelse(d1b <= d2b, 1, 2)
subjudul("Iterasi 2: jarak ke centroid baru")
print(data.frame(Mhs = B$Mahasiswa, `d ke C1` = round(d1b, 3), `d ke C2` = round(d2b, 3),
                 Cluster = cl1, check.names = FALSE), row.names = FALSE)
cat("\n  Ada mahasiswa berpindah cluster? ", ifelse(any(cl0 != cl1), "YA", "TIDAK (konvergen)"), "\n", sep = "")

# ---- kmeans() bawaan R dengan centroid awal yang sama ----
init <- rbind(C1, C2)
km <- kmeans(X, centers = init, algorithm = "Lloyd", iter.max = 10)
subjudul("Hasil fungsi kmeans() bawaan R")
print(data.frame(Mhs = B$Mahasiswa, Cluster = km$cluster), row.names = FALSE)
cat("\n  Centroid akhir:\n"); print(round(km$centers, 3))
cat(sprintf("\n  WSS per cluster = %s | Total WSS = %.3f | Between/Total SS = %.1f%%\n",
            paste(sprintf("%.3f", km$withinss), collapse = " & "),
            km$tot.withinss, 100 * km$betweenss / km$totss))

subjudul("Perbandingan dengan perhitungan manual")
cek("Cluster iterasi 1: {A,B,C}=1 dan {D,E,F}=2",
    identical(as.integer(cl0), c(1L, 1L, 1L, 2L, 2L, 2L)))
cek("Centroid baru C1 = (2.333, 1.333)", isTRUE(all.equal(unname(C1b), c(7/3, 4/3))))
cek("Centroid baru C2 = (7.333, 7.333)", isTRUE(all.equal(unname(C2b), c(22/3, 22/3))))
cek("Iterasi 2 tidak ada perpindahan",  all(cl0 == cl1))
cek("kmeans() R: keanggotaan sama dengan manual",
    identical(as.integer(km$cluster), as.integer(cl1)))
cek("kmeans() R: total WSS = 2.667", isTRUE(all.equal(km$tot.withinss, 8/3)))

# ---- Profil cluster ----
subjudul("Karakteristik cluster")
profil <- data.frame(Cluster = 1:2, Anggota = as.vector(table(km$cluster)),
                     `Rata2 belajar` = round(km$centers[, 1], 2),
                     `Rata2 praktikum` = round(km$centers[, 2], 2), check.names = FALSE)
print(profil, row.names = FALSE)

# =====================================================================
# TASK 4 - EKSPERIMEN TAMBAHAN: THRESHOLD 0.5 vs 0.7 PADA DATASET LAIN (C)
# =====================================================================
judul("TASK 4 - EKSPERIMEN THRESHOLD PADA DATASET LAIN (Dataset C)")
cat("  Model sama (z = -6 + 0.1*X1 + 0.05*X2), tetapi datanya mahasiswa lain (10 orang).\n")

C <- data.frame(
  Mahasiswa     = paste0("S", 1:10),
  X1_JamBelajar = c(10, 20, 30, 35, 28, 45, 38, 22, 42, 18),
  X2_Kehadiran  = c(50, 70, 65, 80, 75, 90, 55, 85, 60, 90),
  Y_Aktual      = c(0,  0,  0,  1,  1,  1,  0,  1,  1,  0))

C$z <- b0 + b1 * C$X1_JamBelajar + b2 * C$X2_Kehadiran
C$P <- 1 / (1 + exp(-C$z))
C$Pred_0.5 <- prediksi(C$P, 0.5)
C$Pred_0.7 <- prediksi(C$P, 0.7)
C$Berubah  <- C$Pred_0.5 != C$Pred_0.7

subjudul("Kondisi awal (threshold 0.5) dan setelah perubahan (threshold 0.7)")
tabelC <- data.frame(
  Mhs = C$Mahasiswa, X1 = C$X1_JamBelajar, X2 = C$X2_Kehadiran,
  Aktual = lbl(C$Y_Aktual), z = sprintf("%.2f", C$z), P = sprintf("%.4f", C$P),
  `Pred 0.5` = lbl(C$Pred_0.5), `Pred 0.7` = lbl(C$Pred_0.7),
  Berubah = ifelse(C$Berubah, "<< YA", "-"), check.names = FALSE)
print(tabelC, row.names = FALSE, right = FALSE)

eC05 <- evaluasi(C$Y_Aktual, C$Pred_0.5); cetak_cm(eC05, 0.5)
eC07 <- evaluasi(C$Y_Aktual, C$Pred_0.7); cetak_cm(eC07, 0.7)

subjudul("Ringkasan perbandingan threshold (Dataset C)")
hasil <- data.frame(
  Threshold = c(0.5, 0.7),
  TP = c(eC05$TP, eC07$TP), FP = c(eC05$FP, eC07$FP),
  TN = c(eC05$TN, eC07$TN), FN = c(eC05$FN, eC07$FN),
  Accuracy = sprintf("%.1f%%", 100 * c(eC05$accuracy, eC07$accuracy)),
  Precision = fmt(c(eC05$precision, eC07$precision)),
  Recall = fmt(c(eC05$recall, eC07$recall)))
print(hasil, row.names = FALSE)

subjudul("Mahasiswa yang berubah prediksi (0.5 -> 0.7)")
cat("  ", paste(C$Mahasiswa[C$Berubah], collapse = ", "), "\n", sep = "")

subjudul("Perbandingan dengan perhitungan manual")
cek("Threshold 0.5: TP=5, FP=3, TN=2, FN=0",
    identical(c(eC05$TP, eC05$FP, eC05$TN, eC05$FN), c(5L, 3L, 2L, 0L)))
cek("Accuracy 0.5 = 70%", isTRUE(all.equal(eC05$accuracy, 0.7)))
cek("Threshold 0.7: TP=3, FP=0, TN=5, FN=2",
    identical(c(eC07$TP, eC07$FP, eC07$TN, eC07$FN), c(3L, 0L, 5L, 2L)))
cek("Accuracy 0.7 = 80%", isTRUE(all.equal(eC07$accuracy, 0.8)))
cek("Prediksi berubah = S3, S5, S7, S8, S10",
    identical(C$Mahasiswa[C$Berubah], c("S3", "S5", "S7", "S8", "S10")))

cat("\n  Catatan: probabilitas terkecil di antara mahasiswa yang benar-benar lulus = ",
    sprintf("%.4f", min(C$P[C$Y_Aktual == 1])), " (S8).\n",
    "  Pada threshold 0.7, mahasiswa lulus dengan P di bawah 0.7 (S5 dan S8) menjadi False Negative,\n",
    "  sedangkan semua False Positive hilang. Jadi menaikkan threshold menukar FP dengan FN.\n", sep = "")

write.csv(C, file.path(dir_out, "dataset_C_eksperimen.csv"), row.names = FALSE)

# ---- simpan hasil ke CSV ----
write.csv(tabelA, file.path(dir_out, "hasil_logreg.csv"), row.names = FALSE)
write.csv(data.frame(B, Cluster = km$cluster), file.path(dir_out, "hasil_kmeans.csv"), row.names = FALSE)

# =====================================================================
# VISUALISASI (4 plot: probabilitas, K-Means, dan 2 plot Task 4)
# =====================================================================
kol <- c(warna$biru, warna$oranye)

# 1. Probabilitas per mahasiswa
plot_prob <- function() {
  b <- barplot(A$P, names.arg = A$Mahasiswa, border = NA, ylim = c(0, 1.12),
               col = ifelse(A$Y_Aktual == 1, warna$hijau, warna$abu),
               ylab = "P(Y = 1)", main = "Probabilitas Kelulusan per Mahasiswa")
  abline(h = c(0.5, 0.7), lty = c(2, 3), lwd = 2, col = c(warna$gelap, warna$merah))
  text(b, A$P, sprintf("%.3f", A$P), pos = 3, cex = 0.8)
  legend("topleft", bty = "n", cex = 0.8,
         legend = c("Aktual lulus", "Aktual tidak lulus", "Threshold 0.5", "Threshold 0.7"),
         fill = c(warna$hijau, warna$abu, NA, NA), border = NA,
         lty = c(NA, NA, 2, 3), lwd = c(NA, NA, 2, 2),
         col = c(NA, NA, warna$gelap, warna$merah))
}

# 2. Hasil K-Means (hull cluster + pergerakan centroid)
plot_kmeans <- function() {
  plot(X, type = "n", xlim = c(0, 10), ylim = c(0, 10),
       xlab = "Jam belajar per minggu", ylab = "Jam praktikum per minggu",
       main = "Hasil K-Means (K = 2)")
  grid(col = "grey90")
  for (k in 1:2) {
    idx <- which(km$cluster == k)
    h <- idx[chull(X[idx, , drop = FALSE])]
    polygon(X[h, 1], X[h, 2], col = adjustcolor(kol[k], 0.2), border = kol[k], lty = 2)
  }
  arrows(init[, 1], init[, 2], km$centers[, 1], km$centers[, 2],
         length = 0.1, lwd = 1.5, col = warna$gelap)
  points(init, pch = 5, cex = 2, lwd = 2, col = kol)
  points(X, pch = 19, cex = 2.2, col = kol[km$cluster])
  text(X[, 1], X[, 2], rownames(X), pos = 3, cex = 0.9)
  points(km$centers, pch = 8, cex = 2.5, lwd = 2, col = kol)
  legend("bottomright", bty = "n", cex = 0.85,
         legend = c("Cluster 1", "Cluster 2", "Centroid awal", "Centroid akhir"),
         pch = c(19, 19, 5, 8), col = c(kol, "black", "black"))
}

# 3. Task 4 - Probabilitas Dataset C, zona 0.5-0.7 dan mahasiswa yang berubah prediksi
plot_task4_prob <- function() {
  b <- barplot(C$P, names.arg = C$Mahasiswa, border = NA, ylim = c(0, 1.18),
               col = ifelse(C$Y_Aktual == 1, warna$hijau, warna$abu),
               ylab = "P(Y = 1)",
               main = "Task 4 - Probabilitas Dataset C: Threshold 0.5 vs 0.7")
  # zona di antara kedua threshold: mahasiswa di sini berubah prediksi
  rect(par("usr")[1], 0.5, par("usr")[2], 0.7, border = NA,
       col = adjustcolor(warna$merah, 0.10))
  barplot(C$P, border = NA, col = ifelse(C$Y_Aktual == 1, warna$hijau, warna$abu),
          axes = FALSE, add = TRUE)
  # bingkai merah untuk mahasiswa yang berubah (Lulus -> Tidak lulus)
  lebar <- diff(b[1:2]) * 0.4
  rect(b[C$Berubah] - lebar, 0, b[C$Berubah] + lebar, C$P[C$Berubah],
       border = warna$merah, lwd = 2.5)
  abline(h = c(0.5, 0.7), lty = c(2, 3), lwd = 2, col = c(warna$gelap, warna$merah))
  text(b, C$P, sprintf("%.3f", C$P), pos = 3, cex = 0.8)
  # status pada threshold 0.7 untuk mahasiswa yang berubah
  status07 <- ifelse(C$Y_Aktual == 1, "jadi FN", "FP hilang")
  text(b[C$Berubah], 0.25, status07[C$Berubah], cex = 0.72, font = 2, col = "white")
  legend("topleft", bty = "n", cex = 0.8, ncol = 2,
         legend = c("Aktual lulus", "Aktual tidak lulus", "Threshold 0.5", "Threshold 0.7",
                    "Berubah prediksi", "Zona 0.5 - 0.7"),
         fill = c(warna$hijau, warna$abu, NA, NA, NA, adjustcolor(warna$merah, 0.10)),
         border = c(NA, NA, NA, NA, warna$merah, NA),
         lty = c(NA, NA, 2, 3, NA, NA), lwd = c(NA, NA, 2, 2, NA, NA),
         col = c(NA, NA, warna$gelap, warna$merah, NA, NA))
}

# 4. Task 4 - Perbandingan confusion matrix dan metrik pada threshold 0.5 vs 0.7
plot_task4_metrik <- function() {
  op <- par(mfrow = c(1, 2), oma = c(0, 0, 2, 0))
  on.exit(par(op))
  # (a) jumlah TP, FP, TN, FN
  m_cm <- rbind(`0.5` = c(TP = eC05$TP, FP = eC05$FP, TN = eC05$TN, FN = eC05$FN),
                `0.7` = c(TP = eC07$TP, FP = eC07$FP, TN = eC07$TN, FN = eC07$FN))
  b1 <- barplot(m_cm, beside = TRUE, col = kol, border = NA,
                ylim = c(0, max(m_cm) * 1.35), ylab = "Jumlah mahasiswa",
                main = "Confusion matrix")
  text(b1, m_cm, m_cm, pos = 3, cex = 0.85)
  legend("topright", bty = "n", cex = 0.8, fill = kol, border = NA,
         legend = c("Threshold 0.5", "Threshold 0.7"))
  # (b) Accuracy, Precision, Recall
  nol <- function(x) ifelse(is.na(x), 0, x)
  m_met <- rbind(`0.5` = c(Accuracy = eC05$accuracy, Precision = nol(eC05$precision),
                           Recall = nol(eC05$recall)),
                 `0.7` = c(Accuracy = eC07$accuracy, Precision = nol(eC07$precision),
                           Recall = nol(eC07$recall)))
  b2 <- barplot(m_met, beside = TRUE, col = kol, border = NA, ylim = c(0, 1.3),
                ylab = "Nilai", main = "Metrik evaluasi")
  text(b2, m_met, sprintf("%.2f", m_met), pos = 3, cex = 0.85)
  legend("topright", bty = "n", cex = 0.8, fill = kol, border = NA,
         legend = c("Threshold 0.5", "Threshold 0.7"))
  mtext("Task 4 - Dataset C: Threshold 0.5 vs 0.7", outer = TRUE, font = 2, cex = 1.2)
}

daftar <- list("1_probabilitas" = plot_prob, "2_kmeans_cluster" = plot_kmeans,
               "3_task4_probabilitas_datasetC" = plot_task4_prob,
               "4_task4_perbandingan_threshold" = plot_task4_metrik)

# tampilkan di panel Plots (gunakan tanda panah untuk berpindah antar plot)
for (f in daftar) f()

# simpan: PNG per plot + 1 PDF gabungan
for (nm in names(daftar)) {
  png(file.path(dir_out, paste0(nm, ".png")), width = 9, height = 5.5, units = "in", res = 150)
  daftar[[nm]]()
  invisible(dev.off())
}
pdf(file.path(dir_out, "Semua_Plot.pdf"), width = 9, height = 5.5)
for (f in daftar) f()
invisible(dev.off())

judul("SELESAI")
cat("  Plot & CSV hasil tersimpan di folder: ", normalizePath(dir_out), "\n", sep = "")
