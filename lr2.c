/*  lr1_mpi.c Лабораторная работа 1,
    способ 2: C + MPI
    Задача Коши для системы ОДУ на [t0, T] = [0, 1].
    Параллелизм: компоненты распределяются между процессами.
    Правая часть зависит от ВСЕГО вектора, поэтому:
      - каждый процесс держит ПОЛНУЮ копию y и tmp;
      - свои компоненты он вычисляет сам, а полный вектор
        собирается через MPI_Allgatherv после каждой фазы
        (аналог барьера из pthread-версии).

Сборка: mpicc -O2 -Wall -std=gnu99 lr1_mpi.c -o lr1_mpi -lm
Запуск: mpirun -np P ./lr1_mpi [eps] [dim] [M] */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <mpi.h>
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
static int    nprocs;                // число процессов P
static int    myrank;                // номер текущего процесса
static int    dim;                   // k - размерность системы
static int    nsum;                  // M - число членов ряда
static double *acoef;                // a_m = 1/m^2 (динамический, под любое M)
static double *lam;                  // lam_j = 0.005*j (тест 1)
static const double u0 = 1.0;        // начальное условие (фиксировано)

static double t_start = 0.0, t_end = 1.0;

// параметры текущего прогона
static int    nsteps;                // число шагов по времени
static double tau;                   // шаг по времени

// разбиение компонент между процессами
static int *counts;                  // counts[r] - число компонент процесса r
static int *displs;                  // displs[r] - начальный индекс процесса r
static int nloc;                    // число компонент ТЕКУЩЕГО процесса
static int i_begin;                 // первый глобальный индекс своих компонент

// буферы: полные копии - на каждом процессе, свои куски - локальные
static double *yfull, *tmpfull;      // полные векторы (актуальны после сборки)
static double *yloc;                 // свои компоненты решения
static double *tmploc;               // свои компоненты tmp
static double *K1, *K2, *K3, *K4;    // СВОИ компоненты стадий РК4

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
// Каждый процесс заполняет СВОИ компоненты, затем сборка полного вектора
static void set_ic(int kind)
{
    for (int li = 0; li < nloc; ++li) {
        int i = i_begin + li;
        if (kind == 0)
            yloc[li] = u0;
        else
            yloc[li] = u0 + 0.1 * sin(2.0 * M_PI * (double)(i + 1) / (double)dim);
    }
    MPI_Allgatherv(yloc, nloc, MPI_DOUBLE, yfull,
                   counts, displs, MPI_DOUBLE, MPI_COMM_WORLD);
}

// Основные методы

/* Полный шаг РК4 в момент t_n.
   Каждый процесс вычисляет ТОЛЬКО свои компоненты K1..K4 и tmp.
   Правая часть f(i, t, u) читает ВЕСЬ вектор u - поэтому после
   каждого обновления tmp (и y) выполняется MPI_Allgatherv:
   все процессы получают полный актуальный вектор.
   На один шаг - 4 сборки (после tmp для K2, K3, K4 и после y). */
static void rk4_step(double t_n)
{
    const double h = tau;

    // K1 = f(t_n, y): полная копия yfull актуальна
    for (int li = 0; li < nloc; ++li)
        K1[li] = f(i_begin + li, t_n, yfull);

    // tmp = y + (h/2) K1 (свои компоненты) и сборка полного tmp
    for (int li = 0; li < nloc; ++li)
        tmploc[li] = yfull[i_begin + li] + 0.5 * h * K1[li];
    MPI_Allgatherv(tmploc, nloc, MPI_DOUBLE, tmpfull,
                   counts, displs, MPI_DOUBLE, MPI_COMM_WORLD);

    // K2 = f(t_n + h/2, tmp)
    for (int li = 0; li < nloc; ++li)
        K2[li] = f(i_begin + li, t_n + 0.5 * h, tmpfull);

    // tmp = y + (h/2) K2 и сборка
    for (int li = 0; li < nloc; ++li)
        tmploc[li] = yfull[i_begin + li] + 0.5 * h * K2[li];
    MPI_Allgatherv(tmploc, nloc, MPI_DOUBLE, tmpfull,
                   counts, displs, MPI_DOUBLE, MPI_COMM_WORLD);

    // K3 = f(t_n + h/2, tmp)
    for (int li = 0; li < nloc; ++li)
        K3[li] = f(i_begin + li, t_n + 0.5 * h, tmpfull);

    // tmp = y + h*K3 и сборка
    for (int li = 0; li < nloc; ++li)
        tmploc[li] = yfull[i_begin + li] + h * K3[li];
    MPI_Allgatherv(tmploc, nloc, MPI_DOUBLE, tmpfull,
                   counts, displs, MPI_DOUBLE, MPI_COMM_WORLD);

    // K4 = f(t_n + h, tmp)
    for (int li = 0; li < nloc; ++li)
        K4[li] = f(i_begin + li, t_n + h, tmpfull);

    // y_{n+1} = y_n + (h/6)(K1 + 2K2 + 2K3 + K4) и сборка полного y
    const double c = h / 6.0;
    for (int li = 0; li < nloc; ++li)
        yloc[li] += c * (K1[li] + 2.0 * K2[li] + 2.0 * K3[li] + K4[li]);
    MPI_Allgatherv(yloc, nloc, MPI_DOUBLE, yfull,
                   counts, displs, MPI_DOUBLE, MPI_COMM_WORLD);
}

/* Один прогон РК4: nsteps шагов.
   Все процессы выполняют ОДНИ И ТЕ ЖЕ шаги, каждый по своей части
   компонент. ПАРАЛЛЕЛИЗМ МЕЖДУ ШАГАМИ ОТСУТСТВУЕТ. последовательная
   связь по времени, как и в pthread. */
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
    const double thr = 15.0 * eps;        // порог критерия Рунге при p = 4
    const double w_total0 = MPI_Wtime();  // старт замера времени ВЕСЬ тест

    f = f_table[kind];

    double *y_prev = malloc((size_t)dim * sizeof(double));
    double *y_new  = malloc((size_t)dim * sizeof(double));

    if (myrank == 0)
        printf("t0 = %.1f, T = %.1f, eps = %g, N0 = %d, u0 = %g\n\n",
               t_start, t_end, eps, N0_START, u0);

    // первый прогон на стартовой сетке N0
    int N = N0_START, L = 0;
    double curr_eps = 0.0;

    set_ic(kind);
    nsteps = N;
    tau = (t_end - t_start) / (double)N;
    double w0 = MPI_Wtime();
    run_rk4();
    memcpy(y_prev, yfull, (size_t)dim * sizeof(double));
    double dt = MPI_Wtime() - w0;
    MPI_Allreduce(&dt, &lev[L].time, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    lev[L].N = N; lev[L].diff = 0.0;
    if (myrank == 0)
        printf("N = %6d, процессов = %d, стартовый прогон,  время = %.4f c\n",
               N, nprocs, lev[L].time);

    // удвоение N до выполнения критерия (или исчерпания Lmax)
    do {
        N *= 2;
        set_ic(kind);
        nsteps = N;
        tau = (t_end - t_start) / (double)N;

        w0 = MPI_Wtime();
        run_rk4();
        memcpy(y_new, yfull, (size_t)dim * sizeof(double));
        dt = MPI_Wtime() - w0;

        // равномерная относительная норма разности уровней:
        // каждый процесс - максимум по СВОИМ компонентам, затем MAX по всем
        double lnum = 0.0, lden = 0.0;
        for (int li = 0; li < nloc; ++li) {
            double d = fabs(y_prev[i_begin + li] - y_new[i_begin + li]);
            if (d > lnum) lnum = d;
            double aa = fabs(y_new[i_begin + li]);
            if (aa > lden) lden = aa;
        }
        double num, den;
        MPI_Allreduce(&lnum, &num, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&lden, &den, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        curr_eps = (den > 0.0) ? num / den : num;

        L++;
        lev[L].N = N; lev[L].diff = curr_eps;
        MPI_Allreduce(&dt, &lev[L].time, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        if (myrank == 0)
            printf("N = %6d, процессов = %d, L = %2d, eps_тек = %.3e, время = %.4f c\n",
                   N, nprocs, L, curr_eps, lev[L].time);

        memcpy(y_prev, y_new, (size_t)dim * sizeof(double));
    } while (curr_eps > thr && L < LMAX - 1);

    if (myrank == 0)
        printf("Итог: N = %d, L = %d, процессов = %d\n", N, L + 1, nprocs);

    // тест 1: разность с точным решением (каждый - по своим компонентам)
    if (kind == 0) {
        double lerr = 0.0;
        for (int li = 0; li < nloc; ++li) {
            double e = fabs(y_prev[i_begin + li] - exact1(i_begin + li, t_end));
            if (e > lerr) lerr = e;
        }
        double maxerr;
        MPI_Allreduce(&lerr, &maxerr, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        if (myrank == 0)
            printf("Макс. |y - u_точн| в t = T: %.3e\n", maxerr);
    }

    // тест 2: сводка решения (min/max/сумма через глобальные редукции)
    if (kind == 1) {
        double lmin = 1e300, lmax = -1e300, lsum = 0.0;
        for (int li = 0; li < nloc; ++li) {
            double v = y_prev[i_begin + li];
            if (v < lmin) lmin = v;
            if (v > lmax) lmax = v;
            lsum += v;
        }
        double smin, smax, ssum;
        MPI_Allreduce(&lmin, &smin, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(&lmax, &smax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&lsum, &ssum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        if (myrank == 0)
            printf("Решение в t = T: min = %.4f, max = %.4f, среднее = %.4f\n",
                   smin, smax, ssum / dim);
    }

    // МНК-оценка порядка по последним уровням (lev одинаков на всех - можно
    // считать на каждом процессе, печатает только нулевой)
    if (L >= 2) {
        int use = L < 4 ? L : 4;
        double x[4], z[4];
        for (int i = 0; i < use; ++i) {
            x[i] = log10((double)lev[L - use + 1 + i].N);
            z[i] = log10(lev[L - use + 1 + i].diff + 1e-300);
        }
        double A, B;
        mnk(use, x, z, &A, &B);
        if (myrank == 0)
            printf("МНК: p_* = %.2f (теория: p = 4)\n", -A);
    }

    free(y_prev);
    free(y_new);

    // общее время теста: максимум по всем процессам
    double ltotal = MPI_Wtime() - w_total0, total;
    MPI_Allreduce(&ltotal, &total, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    return total;
}

// Функция запуска
int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    MPI_Comm_rank(MPI_COMM_WORLD, &myrank);

    // аргументы: [eps] [dim] [M] - число процессов задаёт mpirun
    double eps = (argc > 1) ? atof(argv[1]) : 1e-6;
    dim  = (argc > 2) ? atoi(argv[2]) : K_DIM;
    nsum = (argc > 3) ? atoi(argv[3]) : K_SUM;

    // разбиение компонент между процессами: те же куски с перекрытием не более 1
    counts = malloc((size_t)nprocs * sizeof(int));
    displs = malloc((size_t)nprocs * sizeof(int));
    int base = dim / nprocs, rem = dim % nprocs, cur = 0;
    for (int r = 0; r < nprocs; ++r) {
        counts[r] = base + (r < rem ? 1 : 0);
        displs[r] = cur;
        cur += counts[r];
    }
    nloc    = counts[myrank];
    i_begin = displs[myrank];

    // коэффициенты 1/m^2 (динамический массив - любое M)
    acoef = malloc((size_t)(nsum + 1) * sizeof(double));
    acoef[0] = 0.0;
    for (int m = 1; m <= nsum; ++m)
        acoef[m] = 1.0 / ((double)m * (double)m);

    // lam_j = 0.005*j для первого теста
    lam = malloc((size_t)dim * sizeof(double));
    yfull   = malloc((size_t)dim * sizeof(double));
    tmpfull = malloc((size_t)dim * sizeof(double));
    yloc    = malloc((size_t)(nloc > 0 ? nloc : 1) * sizeof(double));
    tmploc  = malloc((size_t)(nloc > 0 ? nloc : 1) * sizeof(double));
    K1 = malloc((size_t)(nloc > 0 ? nloc : 1) * sizeof(double));
    K2 = malloc((size_t)(nloc > 0 ? nloc : 1) * sizeof(double));
    K3 = malloc((size_t)(nloc > 0 ? nloc : 1) * sizeof(double));
    K4 = malloc((size_t)(nloc > 0 ? nloc : 1) * sizeof(double));
    for (int j = 0; j < dim; ++j)
        lam[j] = 0.005 * (double)(j + 1);

    if (myrank == 0)
        printf("Система ОДУ, РК4 (MPI): dim = %d, M = %d, процессов = %d\n",
               dim, nsum, nprocs);

    if (myrank == 0)
        printf("\nТест 1: с точным решением\n");
    total_test1 = adaptive_run(0, eps);

    if (myrank == 0)
        printf("\nТест 2: со сложной нелинейной правой частью\n");
    total_test2 = adaptive_run(1, eps);

    if (myrank == 0)
        printf("\nвремя теста 1 = %.4f c, время теста 2 = %.4f c\n",
               total_test1, total_test2);

    free(acoef); free(lam);
    free(yfull); free(tmpfull);
    free(yloc);  free(tmploc);
    free(K1); free(K2); free(K3); free(K4);
    free(counts); free(displs);
    //завершаем работу с параллельной средой и очищает все внутренние состояния MPI.
    MPI_Finalize();
    return 0;
}
