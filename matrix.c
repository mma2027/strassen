#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define SOFT    "\033[37m"      // light gray
#define BOLDVAR "\033[96;1m"    // bright cyan + bold
#define BLUE    "\033[94m"      // blue
#define OKGREEN "\033[92m"      // green
#define WARNING "\033[93m"      // yellow
#define FAIL    "\033[91m"      // red
#define RESET   "\033[0m"

int STRASSEN_THRESHOLD = 32;    // default

void append_autotune_csv(
    const char *filename,
    int n_orig,
    int n_pad,
    int tune_trials,
    int thr,
    double avg_time,
    int is_best
);

double now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int next_power_of_two(int n) {
    if (n <= 0) return 1;
    int p = 1;
    while (p < n) p <<= 1;
    return p;
}

int nearest_power_of_two(int x) {
    if (x <= 1) return 1;
    int up = next_power_of_two(x);
    int down = up >> 1;
    if (down < 1) return up;
    if (x - down <= up - x) return down;
    return up;
}


double* alloc_matrix(int n) {
    double *M = (double*)malloc(n * n * sizeof(double));
    if (!M) {
        fprintf(stderr, "Allocation failed\n");
        exit(1);
    }
    return M;
}

void fill_random_top_left(double *M, int n_orig, int n_pad) {
    for (int i = 0; i < n_pad * n_pad; i++) {
        M[i] = 0.0;
    }
    for (int i = 0; i < n_orig; i++) {
        for (int j = 0; j < n_orig; j++) {
            M[i*n_pad + j] = (double)rand() / (double)RAND_MAX;
        }
    }
}

void zero_matrix(double *M, int n) {
    for (int i = 0; i < n * n; i++) {
        M[i] = 0.0;
    }
}

void matmul(double *A, double *B, double *C, int n) {
    zero_matrix(C, n);

    for (int i = 0; i < n; i++) {
        for (int k = 0; k < n; k++) {
            double aik = A[i*n + k];
            for (int j = 0; j < n; j++) {
                C[i*n + j] += aik * B[k*n + j];
            }
        }
    }
}

void matmul_block(double *A, int lda,
                  double *B, int ldb,
                  double *C, int ldc,
                  int n) {
    for (int i = 0; i < n; i++) {
        double *c_row = C + i*ldc;
        for (int j = 0; j < n; j++) {
            c_row[j] = 0.0;
        }
    }

    for (int i = 0; i < n; i++) {
        double *a_row = A + i*lda;
        double *c_row = C + i*ldc;
        for (int k = 0; k < n; k++) {
            double aik = a_row[k];
            double *b_row = B + k*ldb;
            for (int j = 0; j < n; j++) {
                c_row[j] += aik * b_row[j];
            }
        }
    }
}

void add_block(double *A, int lda,
               double *B, int ldb,
               double *C, int ldc,
               int n) {
    for (int i = 0; i < n; i++) {
        double *a_row = A + i*lda;
        double *b_row = B + i*ldb;
        double *c_row = C + i*ldc;
        for (int j = 0; j < n; j++) {
            c_row[j] = a_row[j] + b_row[j];
        }
    }
}

void sub_block(double *A, int lda,
               double *B, int ldb,
               double *C, int ldc,
               int n) {
    for (int i = 0; i < n; i++) {
        double *a_row = A + i*lda;
        double *b_row = B + i*ldb;
        double *c_row = C + i*ldc;
        for (int j = 0; j < n; j++) {
            c_row[j] = a_row[j] - b_row[j];
        }
    }
}


static void strassen_rec(double *A, int lda,
                         double *B, int ldb,
                         double *C, int ldc,
                         int n,
                         double *work, int work_size) {
    if (n <= STRASSEN_THRESHOLD) {
        matmul_block(A, lda, B, ldb, C, ldc, n);
        return;
    }

    int m  = n / 2;
    int sz = m * m;

    int need_here = 9 * sz;  // M1..M7, T1, T2
    if (need_here > work_size) {
        fprintf(stderr, "Strassen workspace too small at n=%d\n", n);
        exit(1);
    }

    double *M1 = work;
    double *M2 = M1 + sz;
    double *M3 = M2 + sz;
    double *M4 = M3 + sz;
    double *M5 = M4 + sz;
    double *M6 = M5 + sz;
    double *M7 = M6 + sz;
    double *T1 = M7 + sz;
    double *T2 = T1 + sz;
    double *child_work      = T2 + sz;
    int     child_work_size = work_size - need_here;

    double *A11 = A;
    double *A12 = A + m;
    double *A21 = A + m*lda;
    double *A22 = A + m*lda + m;

    double *B11 = B;
    double *B12 = B + m;
    double *B21 = B + m*ldb;
    double *B22 = B + m*ldb + m;

    double *C11 = C;
    double *C12 = C + m;
    double *C21 = C + m*ldc;
    double *C22 = C + m*ldc + m;

    // x1 = (A11 + A22)(B11 + B22)
    add_block(A11, lda, A22, lda, T1, m, m);
    add_block(B11, ldb, B22, ldb, T2, m, m);
    strassen_rec(T1, m, T2, m, M1, m, m, child_work, child_work_size);

    // x2 = (A21 + A22)B11
    add_block(A21, lda, A22, lda, T1, m, m);
    strassen_rec(T1, m, B11, ldb, M2, m, m, child_work, child_work_size);

    // x3 = A11(B12 - B22)
    sub_block(B12, ldb, B22, ldb, T2, m, m);
    strassen_rec(A11, lda, T2, m, M3, m, m, child_work, child_work_size);

    // x4 = A22(B21 - B11)
    sub_block(B21, ldb, B11, ldb, T2, m, m);
    strassen_rec(A22, lda, T2, m, M4, m, m, child_work, child_work_size);

    // x5 = (A11 + A12)B22
    add_block(A11, lda, A12, lda, T1, m, m);
    strassen_rec(T1, m, B22, ldb, M5, m, m, child_work, child_work_size);

    // x6 = (A21 - A11)(B11 + B12)
    sub_block(A21, lda, A11, lda, T1, m, m);
    add_block(B11, ldb, B12, ldb, T2, m, m);
    strassen_rec(T1, m, T2, m, M6, m, m, child_work, child_work_size);

    // x7 = (A12 - A22)(B21 + B22)
    sub_block(A12, lda, A22, lda, T1, m, m);
    add_block(B21, ldb, B22, ldb, T2, m, m);
    strassen_rec(T1, m, T2, m, M7, m, m, child_work, child_work_size);

    // Combine into C11..C22
    for (int i = 0; i < m; i++) {
        double *c11_row = C11 + i*ldc;
        double *c12_row = C12 + i*ldc;
        double *c21_row = C21 + i*ldc;
        double *c22_row = C22 + i*ldc;

        double *m1_row = M1 + i*m;
        double *m2_row = M2 + i*m;
        double *m3_row = M3 + i*m;
        double *m4_row = M4 + i*m;
        double *m5_row = M5 + i*m;
        double *m6_row = M6 + i*m;
        double *m7_row = M7 + i*m;

        for (int j = 0; j < m; j++) {
            double c11 = m1_row[j] + m4_row[j] - m5_row[j] + m7_row[j];
            double c12 = m3_row[j] + m5_row[j];
            double c21 = m2_row[j] + m4_row[j];
            double c22 = m1_row[j] - m2_row[j] + m3_row[j] + m6_row[j];

            c11_row[j] = c11;
            c12_row[j] = c12;
            c21_row[j] = c21;
            c22_row[j] = c22;
        }
    }
}


void strassen(double *A, double *B, double *C, int n, double *work, int work_size) {
    int needed = 3 * n * n;
    if (work_size < needed) {
        fprintf(stderr, "Top-level workspace too small (have %d, need %d)\n",
                work_size, needed);
        exit(1);
    }
    strassen_rec(A, n, B, n, C, n, n, work, work_size);
}

// visual

void ascii_bar(const char *label, double value, double max_value,
               const char *color, int width) {
    int filled;
    if (max_value <= 0.0) {
        filled = 0;
    } else {
        double frac = value / max_value;
        if (frac < 0.0) frac = 0.0;
        if (frac > 1.0) frac = 1.0;
        filled = (int)(frac * width + 0.5);
        if (filled > width) filled = width;
    }
    int empty = width - filled;

    printf("%s%-10s%s | %s", color, label, RESET, color);
    for (int i = 0; i < filled; i++) printf("█");
    for (int i = 0; i < empty; i++)  printf(" ");
    printf("%s | %s%.6fs%s\n", RESET, color, value, RESET);
}

void ascii_speedup_bar(double speed, const char *label, int width) {
    if (speed > 100.0)  speed = 100.0;
    if (speed < -100.0) speed = -100.0;

    double frac = (speed >= 0.0 ? speed : -speed) / 100.0;
    int filled = (int)(frac * width + 0.5);
    if (filled > width) filled = width;
    int empty = width - filled;

    const char *color = (speed >= 0.0) ? OKGREEN : FAIL;
    const char *sign  = (speed >= 0.0) ? "+" : "";

    printf("%-10s | %s", label, color);
    for (int i = 0; i < filled; i++) printf("█");
    for (int i = 0; i < empty; i++)  printf(" ");
    printf("%s | %s%s%.2f%%%s\n", RESET, color, sign, speed, RESET);
}


typedef struct {
    int    thr;
    double avg_time;
} ThrResult;

int autotune_threshold(int n_orig, int trials_hint) {
    int n_pad = next_power_of_two(n_orig);

    double *A = alloc_matrix(n_pad);
    double *B = alloc_matrix(n_pad);
    double *C = alloc_matrix(n_pad);

    int work_size = 3 * n_pad * n_pad;
    double *work = (double*)malloc(work_size * sizeof(double));
    if (!work) {
        fprintf(stderr, "Workspace allocation failed in autotune\n");
        exit(1);
    }

    int tune_trials = (trials_hint < 3) ? trials_hint : 3;
    if (tune_trials <= 0) tune_trials = 1;

    srand((unsigned int)time(NULL));
    fill_random_top_left(A, n_orig, n_pad);
    fill_random_top_left(B, n_orig, n_pad);

    ThrResult results[32];
    int count = 0;

    double best_time = 1e99;
    int best_thr = 1;

    printf("\n%s=== Strassen Threshold Autotune (n=%d, padded=%d, trials=%d) ===%s\n",
           BOLDVAR, n_orig, n_pad, tune_trials, RESET);
    printf("%s%-10s | %-14s%s\n", SOFT, "Threshold", "Avg Time (s)", RESET);
    printf("%s-----------+----------------%s\n", SOFT, RESET);

    for (int thr = 1; thr <= n_pad; thr <<= 1) {
        STRASSEN_THRESHOLD = thr;

        double sum = 0.0;
        for (int t = 0; t < tune_trials; t++) {
            zero_matrix(C, n_pad);
            double t1 = now_seconds();
            strassen(A, B, C, n_pad, work, work_size);
            double t2 = now_seconds();
            sum += (t2 - t1);
        }
        double avg = sum / tune_trials;

        results[count].thr = thr;
        results[count].avg_time = avg;
        count++;

        if (avg < best_time) {
            best_time = avg;
            best_thr = thr;
        }
    }

    // Export autotune data to CSV (one row per threshold)
    for (int i = 0; i < count; i++) {
        int thr = results[i].thr;
        double avg = results[i].avg_time;
        int is_best = (thr == best_thr) ? 1 : 0;
        append_autotune_csv(
            "autotune.csv",
            n_orig,
            n_pad,
            tune_trials,
            thr,
            avg,
            is_best
        );
    }

    // pretty table
    for (int i = 0; i < count; i++) {
        int thr = results[i].thr;
        double avg = results[i].avg_time;
        const char *color = (thr == best_thr) ? OKGREEN : BLUE;
        const char *marker = (thr == best_thr) ? "  <-- best" : "";
        printf("%s%10d%s | %s%14.6f%s%s\n",
               color, thr, RESET,
               color, avg, RESET, marker);
    }

    printf("\n%sAuto-tuned Strassen base-case threshold: %s%d%s\n\n",
           SOFT, OKGREEN, best_thr, RESET);

    free(A);
    free(B);
    free(C);
    free(work);

    return best_thr;
}

void append_csv(
    const char *filename,
    int n_orig,
    int n_pad,
    int trials,
    int threshold,
    double std_avg,
    double std_min,
    double std_max,
    double strat_avg,
    double strat_min,
    double strat_max,
    double avg_speed,
    double min_speed,
    double max_speed
) {
    FILE *f = fopen(filename, "a");
    if (!f) {
        fprintf(stderr, "Could not open CSV file for writing.\n");
        return;
    }

    // If file is empty, print header.
    fseek(f, 0, SEEK_END);
    if (ftell(f) == 0) {
        fprintf(f,
            "n_orig,n_pad,trials,threshold,"
            "std_avg,std_min,std_max,"
            "strat_avg,strat_min,strat_max,"
            "avg_speed,min_speed,max_speed\n");
    }

    fprintf(f,
        "%d,%d,%d,%d,"
        "%.8f,%.8f,%.8f,"
        "%.8f,%.8f,%.8f,"
        "%.4f,%.4f,%.4f\n",
        n_orig, n_pad, trials, threshold,
        std_avg, std_min, std_max,
        strat_avg, strat_min, strat_max,
        avg_speed, min_speed, max_speed
    );

    fclose(f);
}

void append_trial_csv(
    const char *filename,
    int n_orig,
    int n_pad,
    int trials,
    int trial_index,
    const char *algo,   // "standard" or "strassen"
    int threshold,
    double time_sec
) {
    FILE *f = fopen(filename, "a");
    if (!f) {
        fprintf(stderr, "Could not open trials CSV file for writing.\n");
        return;
    }

    // If file is empty, print header.
    fseek(f, 0, SEEK_END);
    if (ftell(f) == 0) {
        fprintf(f,
            "n_orig,n_pad,trials,trial_index,algo,threshold,time_sec\n");
    }

    fprintf(f,
        "%d,%d,%d,%d,%s,%d,%.8f\n",
        n_orig, n_pad, trials, trial_index, algo, threshold, time_sec
    );

    fclose(f);
}

void append_autotune_csv(
    const char *filename,
    int n_orig,
    int n_pad,
    int tune_trials,
    int thr,
    double avg_time,
    int is_best
) {
    FILE *f = fopen(filename, "a");
    if (!f) {
        fprintf(stderr, "Could not open autotune CSV file for writing.\n");
        return;
    }

    // If file is empty, print header.
    fseek(f, 0, SEEK_END);
    if (ftell(f) == 0) {
        fprintf(f,
            "n_orig,n_pad,tune_trials,threshold,avg_time,is_best\n");
    }

    fprintf(f,
        "%d,%d,%d,%d,%.8f,%d\n",
        n_orig, n_pad, tune_trials, thr, avg_time, is_best
    );

    fclose(f);
}


void benchmark(int n_orig, int trials) {
    int n_pad = next_power_of_two(n_orig);

    printf("\n%s=== C Benchmark n=%d (padded to %d), trials=%d ===%s\n",
           BOLDVAR, n_orig, n_pad, trials, RESET);
    printf("%s[Strassen base-case threshold: %d]%s\n",
           SOFT, STRASSEN_THRESHOLD, RESET);

    double *A  = alloc_matrix(n_pad);
    double *B  = alloc_matrix(n_pad);
    double *C1 = alloc_matrix(n_pad);
    double *C2 = alloc_matrix(n_pad);

    int work_size = 3 * n_pad * n_pad;
    double *work  = (double*)malloc(work_size * sizeof(double));
    if (!work) {
        fprintf(stderr, "Workspace allocation failed\n");
        exit(1);
    }

    srand((unsigned int)time(NULL));

    // ---------- Standard multiply stats ----------
    double std_sum = 0.0, std_min = 1e99, std_max = 0.0;

    for (int t = 0; t < trials; t++) {
        fill_random_top_left(A, n_orig, n_pad);
        fill_random_top_left(B, n_orig, n_pad);

        double t1 = now_seconds();
        matmul(A, B, C1, n_pad);
        double t2 = now_seconds();
        double dt = t2 - t1;

        std_sum += dt;
        if (dt < std_min) std_min = dt;
        if (dt > std_max) std_max = dt;

        // log this trial for standard algorithm
        append_trial_csv(
            "trials.csv",
            n_orig,
            n_pad,
            trials,
            t,              // trial index
            "standard",
            STRASSEN_THRESHOLD,
            dt
        );
    }

    double std_avg = std_sum / trials;

    // ---------- Strassen stats ----------
    double strat_sum = 0.0, strat_min = 1e99, strat_max = 0.0;

    for (int t = 0; t < trials; t++) {
        fill_random_top_left(A, n_orig, n_pad);
        fill_random_top_left(B, n_orig, n_pad);

        double t1 = now_seconds();
        strassen(A, B, C2, n_pad, work, work_size);
        double t2 = now_seconds();
        double dt = t2 - t1;

        strat_sum += dt;
        if (dt < strat_min) strat_min = dt;
        if (dt > strat_max) strat_max = dt;

        // log this trial for Strassen algorithm
        append_trial_csv(
            "trials.csv",
            n_orig,
            n_pad,
            trials,
            t,              // trial index
            "strassen",
            STRASSEN_THRESHOLD,
            dt
        );
    }

    double strat_avg = strat_sum / trials;

    // ---------- Speedups ----------
    double avg_speed = 100.0 * (std_avg - strat_avg) / std_avg;
    double min_speed = 100.0 * (std_min - strat_min) / std_min;
    double max_speed = 100.0 * (std_max - strat_max) / std_max;

    // ---------- Pretty prints ----------
    printf("\n%s%s--- Standard Multiplication ---\n%s", BOLDVAR, SOFT, RESET);
    printf("  %savg%s: %s%.6fs%s\n", BLUE,    RESET, BLUE,    std_avg,   RESET);
    printf("  %smin%s: %s%.6fs%s\n", OKGREEN, RESET, OKGREEN, std_min,   RESET);
    printf("  %smax%s: %s%.6fs%s\n", WARNING, RESET, WARNING, std_max,   RESET);

    printf("\n%s%s--- Strassen Multiplication ---\n%s", BOLDVAR, SOFT, RESET);
    printf("  %savg%s: %s%.6fs%s\n", BLUE,    RESET, BLUE,    strat_avg, RESET);
    printf("  %smin%s: %s%.6fs%s\n", OKGREEN, RESET, OKGREEN, strat_min, RESET);
    printf("  %smax%s: %s%.6fs%s\n", WARNING, RESET, WARNING, strat_max, RESET);

    printf("\n%s%s--- Speedup (Strassen faster = positive) ---\n%s",
           BOLDVAR, SOFT, RESET);

    const char *avg_color = (avg_speed >= 0.0) ? OKGREEN : FAIL;
    const char *min_color = (min_speed >= 0.0) ? OKGREEN : FAIL;
    const char *max_color = (max_speed >= 0.0) ? OKGREEN : FAIL;

    printf("  %savg%s: %s%+6.2f%%%s\n", BLUE,    RESET, avg_color, avg_speed,  RESET);
    printf("  %smin%s: %s%+6.2f%%%s\n", OKGREEN, RESET, min_color, min_speed,  RESET);
    printf("  %smax%s: %s%+6.2f%%%s\n", WARNING, RESET, max_color, max_speed,  RESET);

    printf("\n%s%s--- ASCII Visualization (avg times) ---\n%s",
           BOLDVAR, SOFT, RESET);

    double max_avg = (std_avg > strat_avg) ? std_avg : strat_avg;
    ascii_bar("Standard", std_avg,   max_avg, BLUE,    40);
    ascii_bar("Strassen", strat_avg, max_avg, OKGREEN, 40);
    ascii_speedup_bar(avg_speed, "Speedup", 40);

    // ---------- Summary CSV ----------
    append_csv(
        "results.csv",
        n_orig,
        n_pad,
        trials,
        STRASSEN_THRESHOLD,
        std_avg, std_min, std_max,
        strat_avg, strat_min, strat_max,
        avg_speed, min_speed, max_speed
    );

    printf("\n");

    free(A);
    free(B);
    free(C1);
    free(C2);
    free(work);
}



int main(int argc, char *argv[]) {
    if (argc < 3) {
        fprintf(stderr,
            "Usage: %s <matrix_size> <trials> [threshold]\n"
            "  matrix_size can be any positive integer (will be padded to power of 2).\n"
            "  threshold  = desired Strassen base-case size (optional).\n"
            "               It will be rounded to the nearest power of 2.\n"
            "               If omitted or <= 0, the threshold is auto-tuned over\n"
            "               powers of two from 1 up to the padded size.\n",
            argv[0]);
        return 1;
    }

    int n = atoi(argv[1]);
    int trials = atoi(argv[2]);

    if (n <= 0 || trials <= 0) {
        fprintf(stderr, "Error: matrix_size and trials must be positive.\n");
        return 1;
    }

    if (argc >= 4) {
        int thr_input = atoi(argv[3]);
        if (thr_input <= 0) {
            int best = autotune_threshold(n, trials);
            STRASSEN_THRESHOLD = best;
        } else {
            STRASSEN_THRESHOLD = nearest_power_of_two(thr_input);
        }
    } else {
        int best = autotune_threshold(n, trials);
        STRASSEN_THRESHOLD = best;
    }

    benchmark(n, trials);
    return 0;
}
