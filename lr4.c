/*  lr1_omp.c Лабораторная работа 1,
    способ 3: C + OpenMP
    Задача Коши для системы ОДУ на [t0, T] = [0, 1].
    Параллелизм: компоненты распределяются между потоками.
    Правая часть зависит от ВСЕГО вектора, но потоки разделяют
    общую память - векторы y, tmp, K1..K4 лежат в общей памяти,
    каждый поток вычисляет СВОИ компоненты, обмены не нужны
    аналог Allgatherv из MPI-версии выполняется сам собой.

Сборка: gcc -O2 -Wall -std=gnu99 -fopenmp lr4.c -o lr4 -lm
Запуск: OMP_NUM_THREADS=P ./lr1_omp [eps] [dim] [M] */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define K_DIM        10     // размерность системы ДУ по умолчанию
#define K_SUM        10     // число членов нелинейной суммы (M)
#define MAX_LEVELS   16

#define N0_START     10     // стартовое число шагов
#define LMAX         16     // максимальное число удвоений

// Глобальные переменные
static int    nthreads;             // число потоков P
static int    dim;                  // k - размерность системы
static int    nsum;                 // M - число членов ряда
static double *acoef;               // a_m = 1/m^2 (динамический, под любое M)
static double *lam;                 // lam_j = 0.005*j (тест 1)
static const double u0 = 1.0;       // начальное условие (фиксировано)

static double t_start = 0.0, t_end = 1.0;

// параметры текущего прогона
static int    nsteps;               // число шагов по времени
static double tau;                  // шаг по времени

// векторы: в OpenMP они ОБЩИЕ для всех потоков
static double *yfull, *tmpfull;     // полные векторы
static double *K1, *K2, *K3, *K4;   // компоненты стадий РК4

// указатель на текущую правую часть: компонента j в точке (t, u)
typedef double (*rhs_t)(int j, double t, const double *u);
static rhs_t f;

// таблица результатов по уровням (для МНК)
typedef struct {
    int    N;       // число шагов уровня
    double diff;    // разность с предыдущим уровнем
    double time;    // время расчёта уровня, c
} LevelRec;

static LevelRec lev[MAX_LEVELS];

// итоговое время расчёта каждого теста (вся фаза целиком)
static double total_test1 = 0.0;
static double total_test2 = 0.0;

// Правые части
// тест 1: линейная диагональная система u_j' = -lam_j * u_j
static double f1(int j, double t, const double *u)
{
    (void)t;
    return -lam[j] * u[j];
}

// точное решение для теста 1: u_j(t) = u0 * exp(-lam_j * t)
static double exact1(int j, double t)
{
    return u0 * exp(-lam[j] * t);
}

// тест 2: нелинейная система
// связная часть - dim синусов (O(k^2)), ряд - nsum косинусов (O(k*M))
static double f2(int j, double t, const double *u)
{
    (void)t;

    double sum1 = 0.0, uj = u[j];
    for (int s = 0; s < dim; ++s)
        sum1 += sin(u[s] - uj);
    sum1 /= (double)dim;

    double sum2 = 0.0;
    for (int m = 1; m <= nsum; ++m)
        sum2 += acoef[m] * cos((double)m * uj);

    return sum1 + sum2;
}

static const rhs_t f_table[2] = { f1, f2 };

// Вспомогательные функции
// МНК: z = A*x + B
static void mnk(int m, const double *x, const double *z,
                double *A, double *B)
{
    double sx = 0, sz = 0, sxx = 0, sxz = 0;
    for (int i = 0; i < m; ++i) {
        sx += x[i]; sz += z[i];
        sxx += x[i] * x[i]; sxz += x[i] * z[i];
    }
    *A = (m * sxz - sx * sz) / (m * sxx - sx * sx);
    *B = (sz - (*A) * sx) / (double)m;
}

// начальные условия: kind - номер теста.
// Компоненты распределяются между потоками статическим расписанием
static void set_ic(int kind)
{
#pragma omp parallel for schedule(static)
    for (int i = 0; i < dim; ++i) {
        if (kind == 0)
            yfull[i] = u0;
        else
            yfull[i] = u0 + 0.1 * sin(2.0 * M_PI * (double)(i + 1) / (double)dim);
    }
}

// Основные методы

/* Полный шаг РК4 в момент t_n.
   Каждый поток вычисляет СВОИ компоненты K1..K4 и tmp; векторы общие,
   поэтому никакой сборки не требуется - правая часть f(i, t, u) читает
   ВЕСЬ вектор u из общей памяти (в MPI на этом месте стоял Allgatherv).
   На один шаг - те же 4 фазы, но без коммуникаций. */
static void rk4_step(double t_n)
{
    const double h = tau;
    int i;

    // K1 = f(t_n, y): вектор y актуален
#pragma omp parallel for schedule(static)
    for (i = 0; i < dim; ++i)
        K1[i] = f(i, t_n, yfull);

    // tmp = y + (h/2) K1
#pragma omp parallel for schedule(static)
    for (i = 0; i < dim; ++i)
        tmpfull[i] = yfull[i] + 0.5 * h * K1[i];

    // K2 = f(t_n + h/2, tmp)
#pragma omp parallel for schedule(static)
    for (i = 0; i < dim; ++i)
        K2[i] = f(i, t_n + 0.5 * h, tmpfull);

    // tmp = y + (h/2) K2
#pragma omp parallel for schedule(static)
    for (i = 0; i < dim; ++i)
        tmpfull[i] = yfull[i] + 0.5 * h * K2[i];

    // K3 = f(t_n + h/2, tmp)
#pragma omp parallel for schedule(static)
    for (i = 0; i < dim; ++i)
        K3[i] = f(i, t_n + 0.5 * h, tmpfull);

    // tmp = y + h*K3
#pragma omp parallel for schedule(static)
    for (i = 0; i < dim; ++i)
        tmpfull[i] = yfull[i] + h * K3[i];

    // K4 = f(t_n + h, tmp)
#pragma omp parallel for schedule(static)
    for (i = 0; i < dim; ++i)
        K4[i] = f(i, t_n + h, tmpfull);

    // y_{n+1} = y_n + (h/6)(K1 + 2K2 + 2K3 + K4)
    const double c = h / 6.0;
#pragma omp parallel for schedule(static)
    for (i = 0; i < dim; ++i)
        yfull[i] += c * (K1[i] + 2.0 * K2[i] + 2.0 * K3[i] + K4[i]);
}

/* Один прогон РК4: nsteps шагов.
   Потоки выполняют ОДНИ И ТЕ ЖЕ шаги, каждый - свою часть компонент.
   ПАРАЛЛЕЛИЗМ МЕЖДУ ШАГАМИ ОТСУТСТВУЕТ: последовательная связь
   по времени, как и в pthread- и MPI-версиях. */
static void run_rk4(void)
{
    for (int n = 0; n < nsteps; ++n)
        rk4_step(t_start + (double)n * tau);
}

// Расчетная функция для достижения заданной точности eps
// kind: 0 - тест с точным решением, 1 - нелинейная система
// Возврат: общее время расчёта теста, с
static double adaptive_run(int kind, double eps)
{
    const double thr = 15.0 * eps;          // порог критерия Рунге при p = 4
    const double w_total0 = omp_get_wtime();// старт замера времени ВЕСЬ тест

    f = f_table[kind];

    double *y_prev = malloc((size_t)dim * sizeof(double));
    double *y_new  = malloc((size_t)dim * sizeof(double));

    printf("t0 = %.1f, T = %.1f, eps = %g, N0 = %d, u0 = %g\n\n",
           t_start, t_end, eps, N0_START, u0);

    // первый прогон на стартовой сетке N0
    int N = N0_START, L = 0;
    double curr_eps = 0.0;

    set_ic(kind);
    nsteps = N;
    tau = (t_end - t_start) / (double)N;
    double w0 = omp_get_wtime();
    run_rk4();
    memcpy(y_prev, yfull, (size_t)dim * sizeof(double));
    lev[L].time = omp_get_wtime() - w0;
    lev[L].N = N; lev[L].diff = 0.0;
    printf("N = %6d, потоков = %d, стартовый прогон,  время = %.4f c\n",
           N, nthreads, lev[L].time);

    // удвоение N до выполнения критерия (или исчерпания Lmax)
    do {
        N *= 2;
        set_ic(kind);
        nsteps = N;
        tau = (t_end - t_start) / (double)N;

        w0 = omp_get_wtime();
        run_rk4();
        memcpy(y_new, yfull, (size_t)dim * sizeof(double));
        lev[L + 1].time = omp_get_wtime() - w0;

        // равномерная относительная норма разности уровней
        double num = 0.0, den = 0.0;
#pragma omp parallel for reduction(max:num,den) schedule(static)
        for (int i = 0; i < dim; ++i) {
            double d = fabs(y_prev[i] - y_new[i]);
            if (d > num) num = d;
            double aa = fabs(y_new[i]);
            if (aa > den) den = aa;
        }
        curr_eps = (den > 0.0) ? num / den : num;

        L++;
        lev[L].N = N; lev[L].diff = curr_eps;
        printf("N = %6d, потоков = %d, L = %2d, eps_тек = %.3e, время = %.4f c\n",
               N, nthreads, L, curr_eps, lev[L].time);

        memcpy(y_prev, y_new, (size_t)dim * sizeof(double));
    } while (curr_eps > thr && L < LMAX - 1);

    printf("Итог: N = %d, L = %d, потоков = %d\n", N, L + 1, nthreads);

    // тест 1: разность с точным решением
    if (kind == 0) {
        double maxerr = 0.0;
#pragma omp parallel for reduction(max:maxerr) schedule(static)
        for (int i = 0; i < dim; ++i) {
            double e = fabs(y_prev[i] - exact1(i, t_end));
            if (e > maxerr) maxerr = e;
        }
        printf("Макс. |y - u_точн| в t = T: %.3e\n", maxerr);
    }

    // тест 2: сводка решения (min/max/среднее)
    if (kind == 1) {
        double lmin = 1e300, lmax = -1e300, lsum = 0.0;
#pragma omp parallel for reduction(min:lmin) reduction(max:lmax) \
                         reduction(+:lsum) schedule(static)
        for (int i = 0; i < dim; ++i) {
            double v = y_prev[i];
            if (v < lmin) lmin = v;
            if (v > lmax) lmax = v;
            lsum += v;
        }
        printf("Решение в t = T: min = %.4f, max = %.4f, среднее = %.4f\n",
               lmin, lmax, lsum / dim);
    }

    // МНК-оценка порядка по последним уровням
    if (L >= 2) {
        int use = L < 4 ? L : 4;
        double x[4], z[4];
        for (int i = 0; i < use; ++i) {
            x[i] = log10((double)lev[L - use + 1 + i].N);
            z[i] = log10(lev[L - use + 1 + i].diff + 1e-300);
        }
        double A, B;
        mnk(use, x, z, &A, &B);
        printf("МНК: p_* = %.2f (теория: p = 4)\n", -A);
    }

    free(y_prev);
    free(y_new);

    return omp_get_wtime() - w_total0;
}

// Функция запуска
int main(int argc, char **argv)
{
    // аргументы: [eps] [dim] [M] - число потоков задаёт OMP_NUM_THREADS
    double eps = (argc > 1) ? atof(argv[1]) : 1e-6;
    dim  = (argc > 2) ? atoi(argv[2]) : K_DIM;
    nsum = (argc > 3) ? atoi(argv[3]) : K_SUM;
    nthreads = omp_get_max_threads();

    // коэффициенты 1/m^2 (динамический массив - любое M)
    acoef = malloc((size_t)(nsum + 1) * sizeof(double));
    acoef[0] = 0.0;
    for (int m = 1; m <= nsum; ++m)
        acoef[m] = 1.0 / ((double)m * (double)m);

    // lam_j = 0.005*j для первого теста
    lam = malloc((size_t)dim * sizeof(double));
    yfull   = malloc((size_t)dim * sizeof(double));
    tmpfull = malloc((size_t)dim * sizeof(double));
    K1 = malloc((size_t)dim * sizeof(double));
    K2 = malloc((size_t)dim * sizeof(double));
    K3 = malloc((size_t)dim * sizeof(double));
    K4 = malloc((size_t)dim * sizeof(double));
    for (int j = 0; j < dim; ++j)
        lam[j] = 0.005 * (double)(j + 1);

    printf("Система ОДУ, РК4 (OpenMP): dim = %d, M = %d, потоков = %d\n",
           dim, nsum, nthreads);

    printf("\nТест 1: с точным решением\n");
    total_test1 = adaptive_run(0, eps);

    printf("\nТест 2: со сложной нелинейной правой частью\n");
    total_test2 = adaptive_run(1, eps);

    printf("\nвремя теста 1 = %.4f c, время теста 2 = %.4f c\n",
           total_test1, total_test2);

    free(acoef); free(lam);
    free(yfull); free(tmpfull);
    free(K1); free(K2); free(K3); free(K4);

    return 0;
}
