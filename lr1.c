/*  lr1.c Лабораторная работа 1,
    способ 1: C + Linux pthreads
    Задача Коши для системы ОДУ на [t0, T] = [0, 1].
    Параллелизм: каждая стадия K1..K4 распадается на независимые
    вычисления компонент; компоненты распределяются между p потоками.

Сборка: gcc -O2 -Wall -std=gnu99 lr1.c -o lr1 -lm -lpthread
Запуск: ./lr1 [threads] [eps] [dim] [M] */

#define _POSIX_C_SOURCE 200809L   // открывает POSIX-объявления (барьеры и clock_gettime)
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <pthread.h>
#include <time.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define K_DIM        10     // размерность системы ДУ по умолчанию
#define K_SUM        10     // число членов нелинейной суммы (M)
#define MAX_THREADS  48
#define MAX_LEVELS   16

#define N0_START     10     // стартовое число шагов
#define LMAX         16     // максимальное число удвоений

// Глобальные переменные

static int    nthreads;              // число потоков p
static int    dim;                   // k - размерность системы
static int    nsum;                  // M - число членов ряда
static double acoef[K_SUM + 1];      // a_m = 1/m^2
static double *lam;                  // lam_j = 0.005*j (тест 1)
static const double u0 = 1.0;        // начальное условие (фиксировано)

static double t_start = 0.0, t_end = 1.0;

// параметры текущего прогона
static int    nsteps;                // число шагов по времени
static double tau;                   // шаг по времени

// общие буферы (видимы всем потокам)
static double *y;                    // текущее решение
static double *K1, *K2, *K3, *K4;    // стадии РК4 (общие)
static double *tmp;                  // промежуточный вектор y + c*K (ОБЩИЙ!)

// барьер POSIX: синхронизация стадий между потоками
static pthread_barrier_t barrier;

// диапазон компонент, закреплённый за потоком
typedef struct {
    int i_begin;    // первый индекс (включительно)
    int i_end;      // за последним индексом
} ThreadArg;

static ThreadArg args[MAX_THREADS];

// указатель на текущую правую часть: компонента j в точке (t, u)
typedef double (*rhs_t)(int j, double t, const double *u);
//Указатель на функциюex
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

// таблица правых частей: [0] - f1, [1] - f2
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

// текущее время для замеров
static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

// начальные условия: kind - номер теста
static void set_ic(int kind)
{
    if (kind == 0) {
        for (int i = 0; i < dim; ++i)
            y[i] = u0;
    } else {
        for (int i = 0; i < dim; ++i)
            y[i] = u0 + 0.1 * sin(2.0 * M_PI * (double)(i + 1) / (double)dim);
    }
}

// разбиение компонент между потоками: поток q получает [i_begin, i_end)
static void split_ranges(void)
{
    int base = dim / nthreads, rem = dim % nthreads, cur = 0;
    for (int q = 0; q < nthreads; ++q) {
        int cnt = base + (q < rem ? 1 : 0);
        args[q].i_begin = cur;
        args[q].i_end   = cur + cnt;
        cur += cnt;
    }
}

// Основные методы

/* Полный шаг РК4 для диапазона потока ta в момент t_n.
   ПАРАЛЛЕЛИЗМ ВНУТРИ ШАГА:
     - каждая из 8 фаз (4 стадии K1..K4 + 3 обновления tmp и
       финальное обновление y) распадается на независимые
       вычисления СВОЕГО диапазона компонент потока;
     - барьер ПОСЛЕ каждой фазы: следующая фаза читает ВЕСЬ
       общий вектор (tmp, K), поэтому нельзя начинать, пока
       все потоки не завершили предыдущую фазу. */
static void rk4_step(ThreadArg *ta, double t_n)
{
    const double h = tau;

    // K1 = f(t_n, y): каждый поток считает свои компоненты K1[i]
    for (int i = ta->i_begin; i < ta->i_end; ++i)
        K1[i] = f(i, t_n, y);
    //Ожидаем расчет
    pthread_barrier_wait(&barrier); // K1 готов целиком

    // tmp = y + (h/2) K1: подготовка аргумента для K2
    for (int i = ta->i_begin; i < ta->i_end; ++i)
        tmp[i] = y[i] + 0.5 * h * K1[i];
    pthread_barrier_wait(&barrier); // tmp готов целиком

    // K2 = f(t_n + h/2, tmp)
    for (int i = ta->i_begin; i < ta->i_end; ++i)
        K2[i] = f(i, t_n + 0.5 * h, tmp);
    pthread_barrier_wait(&barrier); // K2 готов целиком

    // tmp = y + (h/2) K2: подготовка аргумента для K3
    for (int i = ta->i_begin; i < ta->i_end; ++i)
        tmp[i] = y[i] + 0.5 * h * K2[i];
    pthread_barrier_wait(&barrier); // tmp готов целиком

    // K3 = f(t_n + h/2, tmp)
    for (int i = ta->i_begin; i < ta->i_end; ++i)
        K3[i] = f(i, t_n + 0.5 * h, tmp);
    pthread_barrier_wait(&barrier); // K3 готов целиком

    // tmp = y + h*K3: подготовка аргумента для K4
    for (int i = ta->i_begin; i < ta->i_end; ++i)
        tmp[i] = y[i] + h * K3[i];
    pthread_barrier_wait(&barrier); // tmp готов целиком

    // K4 = f(t_n + h, tmp)
    for (int i = ta->i_begin; i < ta->i_end; ++i)
        K4[i] = f(i, t_n + h, tmp);
    pthread_barrier_wait(&barrier); // K4 готов целиком

    // y_{n+1} = y_n + (h/6)(K1 + 2K2 + 2K3 + K4): обновление решения
    const double c = h / 6.0;
    for (int i = ta->i_begin; i < ta->i_end; ++i)
        y[i] += c * (K1[i] + 2.0 * K2[i] + 2.0 * K3[i] + K4[i]);
    //Ожидаем расчет
    pthread_barrier_wait(&barrier); // y_{n+1} готов целиком для следующего шага
}

/* Последовательный цикл по времени.
   ПАРАЛЛЕЛИЗМ МЕЖДУ ШАГАМИ ОТСУТСТВУЕТ: шаг n+1 требует y_{n+1},
   полученного на шаге n. Все p потоков выполняют ОДНИ И ТЕ ЖЕ шаги,
   каждый по своей части компонент. */
static void *worker_impl(void *arg)
{
    ThreadArg *ta = (ThreadArg *)arg;

    for (int n = 0; n < nsteps; ++n)
        rk4_step(ta, t_start + (double)n * tau);
    return NULL;
}

// Один прогон РК4: nsteps шагов, результат в out
static void run_rk4(double *out)
{
    // инициализация барьера на p участников
    pthread_barrier_init(&barrier, NULL, nthreads);

    // запуск p потоков; каждый получает свой диапазон компонент
    pthread_t th[MAX_THREADS];
    for (int q = 0; q < nthreads; ++q)
        pthread_create(&th[q], NULL, worker_impl, &args[q]);
    // ожидание завершения всех потоков
    for (int q = 0; q < nthreads; ++q)
        pthread_join(th[q], NULL);

    pthread_barrier_destroy(&barrier);

    memcpy(out, y, (size_t)dim * sizeof(double));
}

// Расчетная функция для достижения заданной точности eps
// kind: 0 - тест с точным решением, 1 - нелинейная система
// Возврат: общее время расчёта теста, с
static double adaptive_run(int kind, double eps)
{
    const double thr = 15.0 * eps;        // порог критерия Рунге при p = 4
    const double w_total0 = now_sec();    // старт замера ВЕСЬ тест

    f = f_table[kind];

    static double *y_prev, *y_new;
    y_prev = malloc((size_t)dim * sizeof(double));
    y_new  = malloc((size_t)dim * sizeof(double));

    printf("t0 = %.1f, T = %.1f, eps = %g, N0 = %d, u0 = %g\n\n",
           t_start, t_end, eps, N0_START, u0);

    // первый прогон на стартовой сетке N0
    int N = N0_START, L = 0;
    double curr_eps = 0.0;

    set_ic(kind);
    nsteps = N;
    tau = (t_end - t_start) / (double)N;
    double w0 = now_sec();
    run_rk4(y_prev);
    double w1 = now_sec();
    lev[L].N = N; lev[L].diff = 0.0; lev[L].time = w1 - w0;
    printf("N = %6d, потоков = %d, стартовый прогон,  время = %.4f c\n",
           N, nthreads, w1 - w0);

    // удвоение N до выполнения критерия (или исчерпания Lmax)
    do {
        N *= 2;
        set_ic(kind);
        nsteps = N;
        tau = (t_end - t_start) / (double)N;

        w0 = now_sec();
        run_rk4(y_new);
        w1 = now_sec();

        // равномерная относительная норма разности уровней
        double num = 0.0, den = 0.0;
        for (int j = 0; j < dim; ++j) {
            double d = fabs(y_prev[j] - y_new[j]);
            if (d > num) num = d;
            double aa = fabs(y_new[j]);
            if (aa > den) den = aa;
        }
        curr_eps = (den > 0.0) ? num / den : num;

        L++;
        lev[L].N = N; lev[L].diff = curr_eps; lev[L].time = w1 - w0;
        printf("N = %6d, потоков = %d, L = %2d, eps_тек = %.3e, время = %.4f c\n",
               N, nthreads, L, curr_eps, w1 - w0);

        memcpy(y_prev, y_new, (size_t)dim * sizeof(double));
    } while (curr_eps > thr && L < LMAX - 1);

    printf("Итог: N = %d, L = %d, потоков = %d\n", N, L + 1, nthreads);

    // тест 1: проверка сходимости
    if (kind == 0) {
        double maxerr = 0.0;
        for (int j = 0; j < dim; ++j) {
            double e = fabs(y_prev[j] - exact1(j, t_end));
            if (e > maxerr) maxerr = e;
        }
        printf("Макс. |y - u_точн| в t = T: %.3e\n", maxerr);
    }

    // тест 2: сводка решения
    if (kind == 1) {
        double smin = y_prev[0], smax = y_prev[0], ssum = 0.0;
        for (int j = 0; j < dim; ++j) {
            if (y_prev[j] < smin) smin = y_prev[j];
            if (y_prev[j] > smax) smax = y_prev[j];
            ssum += y_prev[j];
        }
        printf("Решение в t = T: min = %.4f, max = %.4f, среднее = %.4f\n",
               smin, smax, ssum / dim);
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
    return now_sec() - w_total0;   // общее время теста целиком
}

// Функция запуска
int main(int argc, char **argv)
{   
    //Получем вводимые парамеры через условные апператоры
    nthreads = (argc > 1) ? atoi(argv[1]) : 1;
    double eps = (argc > 2) ? atof(argv[2]) : 1e-6;
    dim  = (argc > 3) ? atoi(argv[3]) : K_DIM;
    nsum = (argc > 4) ? atoi(argv[4]) : K_SUM;

    // защита массива args от выхода за границы
    if (nthreads < 1) nthreads = 1;
    if (nthreads > MAX_THREADS) nthreads = MAX_THREADS;

    // коэффициенты 1/m^2
    acoef[0] = 0.0;
    for (int m = 1; m <= nsum; ++m)
        acoef[m] = 1.0 / ((double)m * (double)m);

    // lam_j = 0.005*j для первого теста
    //выделяем память при помощи malloc для рассчетных величин
    lam = malloc((size_t)dim * sizeof(double));
    y   = malloc((size_t)dim * sizeof(double));
    K1  = malloc((size_t)dim * sizeof(double));
    K2  = malloc((size_t)dim * sizeof(double));
    K3  = malloc((size_t)dim * sizeof(double));
    K4  = malloc((size_t)dim * sizeof(double));
    tmp = malloc((size_t)dim * sizeof(double));
    for (int j = 0; j < dim; ++j)
        lam[j] = 0.005 * (double)(j + 1);

    split_ranges();   // разбиение компонент между потоками

    printf("Система ОДУ, РК4 (pthreads): dim = %d, M = %d, потоков = %d\n",
           dim, nsum, nthreads);

    printf("\nТест 1: с точным решением\n");
    total_test1 = adaptive_run(0, eps);

    printf("\nТест 2: со сложной нелинейной правой частью\n");
    total_test2 = adaptive_run(1, eps);

    printf("\nвремя теста 1 = %.4f c, время теста 2 = %.4f c\n",
           total_test1, total_test2);

    free(lam); free(y); free(K1); free(K2); free(K3); free(K4); free(tmp);
    return 0;
}