#  lr3.py Лабораторная работа 3,
#  способ 3: Python + MPI (mpi4py)
#  Задача Коши для системы ОДУ на [t0, T] = [0, 1].
#  Параллелизм: компоненты распределяются между процессами.
#  Правая часть зависит от ВСЕГО вектора, поэтому:
#   - каждый процесс держит ПОЛНУЮ копию y и tmp (массивы numpy);
#   - свои компоненты он вычисляет сам, а полный вектор
#   собирается через comm.Allgatherv после каждой фазы
#   (аналог MPI_Allgatherv из C-версии).
# перед запуском на вычислительно узле активировать компиляторы нужно
# module load compiler/gcc/11.2.0
# module load mpi/openmpi/4.1.3/gcc/11
# module load python/3.10
# source ~/venv_name/bin/activate
#  Запуск: mpirun -np P python3 lr1_mpi.py [eps] [dim] [M]

import sys
import math
import numpy as np
from mpi4py import MPI

comm   = MPI.COMM_WORLD
nprocs = comm.Get_size()
myrank = comm.Get_rank()

N0_START = 10          # стартовое число шагов
LMAX     = 16          # максимальное число удвоений

# глобальные переменные
nprocs_  = nprocs      # число процессов P
myrank_  = myrank      # номер текущего процесса
dim      = 10          # k - размерность системы
nsum     = 10          # M - число членов ряда
u0       = 1.0         # начальное условие (фиксировано)

t_start, t_end = 0.0, 1.0

# параметры текущего прогона
nsteps = 10            # число шагов по времени
tau    = 0.1           # шаг по времени

# разбиение компонент между процессами
counts  = None         # counts[r] - число компонент процесса r
displs  = None         # displs[r] - начальный индекс процесса r
nloc    = 0            # число компонент ТЕКУЩЕГО процесса
i_begin = 0            # первый глобальный индекс своих компонент
idx     = None         # массив глобальных индексов своих компонент (numpy)

# буферы полные копии - на каждом процессе, свои куски - локальные
yfull = tmpfull = None # полные векторы (актуальны после сборки)
yloc = tmploc = None   # свои компоненты решения и tmp
K1 = K2 = K3 = K4 = None  # СВОИ компоненты стадий РК4

acoef = None           # a_m = 1/m^2
lam   = None           # lam_j = 0.005*(j+1) (тест 1)

f = None               # текущая правая часть: f(idx, t, u) -> значения на своих компонентах

# таблица результатов по уровням (для МНК): [N, diff, time]
lev_N, lev_diff, lev_time = [], [], []

#Правые части
# тест 1: линейная диагональная система u_j' = -lam_j * u_j
def f1(idx, t, u):
    return -lam[idx] * u[idx]

# точное решение для теста 1: u_j(t) = u0 * exp(-lam_j * t)
def exact1(idx, t):
    return u0 * np.exp(-lam[idx] * t)

# тест 2: нелинейная система
# связная часть - dim синусов (O(k^2)), ряд - nsum косинусов (O(k*M))
def f2(idx, t, u):
    ul = u[idx]                                # свои компоненты
    diff = u[None, :] - ul[:, None]            # u[s] - u_j для всех s и всех своих j
    sum1 = np.sin(diff).sum(axis=1) / dim
    m = np.arange(1, nsum + 1)
    sum2 = (acoef[None, 1:nsum + 1] * np.cos(np.outer(ul, m.astype(float)))).sum(axis=1)
    return sum1 + sum2

f_table = [f1, f2]

#Вспомогательные функции

# МНК: z = A*x + B
def mnk(m, x, z):
    sx = sz = sxx = sxz = 0.0
    for i in range(m):
        sx += x[i]; sz += z[i]
        sxx += x[i] * x[i]; sxz += x[i] * z[i]
    A = (m * sxz - sx * sz) / (m * sxx - sx * sx)
    B = (sz - A * sx) / m
    return A, B

# начальные условия: kind - номер теста.
# Каждый процесс заполняет СВОИ компоненты, затем сборка полного вектора
def set_ic(kind):
    if kind == 0:
        yloc[:] = u0
    else:
        yloc[:] = u0 + 0.1 * np.sin(2.0 * math.pi * (idx + 1) / dim)
    comm.Allgatherv(yloc, [yfull, counts, displs, MPI.DOUBLE])

#Основные методы

# Полный шаг РК4 в момент t_n.
# Каждый процесс вычисляет ТОЛЬКО свои компоненты K1..K4 и tmp.
# Правая часть f(idx, t, u) читает ВЕСЬ вектор u - поэтому после
# каждого обновления tmp (и y) выполняется comm.Allgatherv:
# все процессы получают полный актуальный вектор.
# На один шаг - 4 сборки (после tmp для K2, K3, K4 и после y).
def rk4_step(t_n):
    h = tau

    # K1 = f(t_n, y): полная копия yfull актуальна
    K1[:] = f(idx, t_n, yfull)
    # tmp = y + (h/2) K1 (свои компоненты) и сборка полного tmp
    tmploc[:] = yfull[idx] + 0.5 * h * K1
    comm.Allgatherv(tmploc, [tmpfull, counts, displs, MPI.DOUBLE])

    # K2 = f(t_n + h/2, tmp)
    K2[:] = f(idx, t_n + 0.5 * h, tmpfull)
    # tmp = y + (h/2) K2 и сборка
    tmploc[:] = yfull[idx] + 0.5 * h * K2
    comm.Allgatherv(tmploc, [tmpfull, counts, displs, MPI.DOUBLE])

    # K3 = f(t_n + h/2, tmp)
    K3[:] = f(idx, t_n + 0.5 * h, tmpfull)
    # tmp = y + h*K3 и сборка
    tmploc[:] = yfull[idx] + h * K3
    comm.Allgatherv(tmploc, [tmpfull, counts, displs, MPI.DOUBLE])

    # K4 = f(t_n + h, tmp)
    K4[:] = f(idx, t_n + h, tmpfull)
    # y_{n+1} = y_n + (h/6)(K1 + 2K2 + 2K3 + K4) и сборка полного y
    c = h / 6.0
    yloc[:] += c * (K1 + 2.0 * K2 + 2.0 * K3 + K4)
    comm.Allgatherv(yloc, [yfull, counts, displs, MPI.DOUBLE])

# Один прогон РК4: nsteps шагов.
# Все процессы выполняют ОДНИ И ТЕ ЖЕ шаги, каждый по своей части
# компонент. ПАРАЛЛЕЛИЗМ МЕЖДУ ШАГАМИ ОТСУТСТВУЕТ: последовательная
# связь по времени, как и в pthread/C-версиях.
def run_rk4():
    for n in range(nsteps):
        rk4_step(t_start + n * tau)

# Расчетная функция для достижения заданной точности eps
# kind: 0 - тест с точным решением, 1 - нелинейная система
# Возврат: общее время расчёта теста, с
def adaptive_run(kind, eps):
    global nsteps, tau, f
    thr = 15.0 * eps                    # порог критерия Рунге при p = 4
    w_total0 = MPI.Wtime()              # старт замера времени ВЕСЬ тест
    #Чистим выводиме в консоль массивы
    lev_N.clear()
    lev_diff.clear()
    lev_time.clear()
    f = f_table[kind]
    y_prev = np.empty(dim)
    y_new  = np.empty(dim)
    if myrank == 0:
        print("t0 = %.1f, T = %.1f, eps = %g, N0 = %d, u0 = %g\n"
              % (t_start, t_end, eps, N0_START, u0))
    # первый прогон на стартовой сетке N0
    N, L = N0_START, 0
    set_ic(kind)
    nsteps = N
    tau = (t_end - t_start) / N
    w0 = MPI.Wtime()
    run_rk4()
    y_prev[:] = yfull
    dt = MPI.Wtime() - w0
    lev_time.append(comm.allreduce(dt, op=MPI.MAX))
    lev_N.append(N); lev_diff.append(0.0)
    if myrank == 0:
        print("N = %6d, процессов = %d, стартовый прогон,  время = %.4f c"
              % (N, nprocs, lev_time[L]))

    # удвоение N до выполнения критерия (или исчерпания Lmax)
    while True:
        N *= 2
        set_ic(kind)
        nsteps = N
        tau = (t_end - t_start) / N

        w0 = MPI.Wtime()
        run_rk4()
        y_new[:] = yfull
        dt = MPI.Wtime() - w0

        # равномерная относительная норма разности уровней:
        # каждый процесс - максимум по СВОИМ компонентам, затем MAX по всем
        lnum = float(np.max(np.abs(y_prev[idx] - y_new[idx]))) if nloc > 0 else 0.0
        lden = float(np.max(np.abs(y_new[idx]))) if nloc > 0 else 0.0
        num = comm.allreduce(lnum, op=MPI.MAX)
        den = comm.allreduce(lden, op=MPI.MAX)
        curr_eps = num / den if den > 0.0 else num

        L += 1
        lev_N.append(N); lev_diff.append(curr_eps)
        lev_time.append(comm.allreduce(dt, op=MPI.MAX))
        if myrank == 0:
            print("N = %6d, процессов = %d, L = %2d, eps_тек = %.3e, время = %.4f c"
                  % (N, nprocs, L, curr_eps, lev_time[L]))

        y_prev[:] = y_new
        if not (curr_eps > thr and L < LMAX - 1):
            break

    if myrank == 0:
        print("Итог: N = %d, L = %d, процессов = %d" % (N, L + 1, nprocs))

    # тест 1: разность с точным решением (каждый - по своим компонентам)
    if kind == 0:
        lerr = float(np.max(np.abs(y_prev[idx] - exact1(idx, t_end)))) if nloc > 0 else 0.0
        maxerr = comm.allreduce(lerr, op=MPI.MAX)
        if myrank == 0:
            print("Макс. |y - u_точн| в t = T: %.3e" % maxerr)

    # тест 2: сводка решения (min/max/сумма через глобальные редукции)
    if kind == 1:
        part = y_prev[idx] if nloc > 0 else np.empty(0)
        smin  = comm.allreduce(float(np.min(part)) if nloc > 0 else 1e300, op=MPI.MIN)
        smax  = comm.allreduce(float(np.max(part)) if nloc > 0 else -1e300, op=MPI.MAX)
        ssum  = comm.allreduce(float(np.sum(part)), op=MPI.SUM)
        if myrank == 0:
            print("Решение в t = T: min = %.4f, max = %.4f, среднее = %.4f"
                  % (smin, smax, ssum / dim))

    # МНК-оценка порядка по последним уровням (lev одинаков на всех -
    # можно считать на каждом процессе, печатает только нулевой)
    if L >= 2:
        use = min(L, 4)
        x = [math.log10(float(lev_N[L - use + 1 + i])) for i in range(use)]
        z = [math.log10(lev_diff[L - use + 1 + i] + 1e-300) for i in range(use)]
        A, B = mnk(use, x, z)
        if myrank == 0:
            print("МНК: p_* = %.2f (теория: p = 4)" % -A)

    # общее время теста: максимум по всем процессам
    return comm.allreduce(MPI.Wtime() - w_total0, op=MPI.MAX)

#Функция запуска
def main():
    global dim, nsum, counts, displs, nloc, i_begin, idx
    global yfull, tmpfull, yloc, tmploc, K1, K2, K3, K4, acoef, lam

    # аргументы: [eps] [dim] [M] - число процессов задаёт mpirun
    eps  = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-6
    dim  = int(sys.argv[2])   if len(sys.argv) > 2 else 10
    nsum = int(sys.argv[3])   if len(sys.argv) > 3 else 10

    # разбиение компонент между процессами: те же куски с перекрытием не более 1
    counts = [0] * nprocs
    displs = [0] * nprocs
    base, rem = divmod(dim, nprocs)
    cur = 0
    for r in range(nprocs):
        counts[r] = base + (1 if r < rem else 0)
        displs[r] = cur
        cur += counts[r]
    nloc    = counts[myrank]
    i_begin = displs[myrank]
    idx = np.arange(i_begin, i_begin + nloc)

    # коэффициенты 1/m^2 (динамический массив - любое M)
    acoef = np.empty(nsum + 1)
    acoef[0] = 0.0
    for m in range(1, nsum + 1):
        acoef[m] = 1.0 / (m * m)

    # lam_j = 0.005*(j+1) для первого теста
    lam = np.array([0.005 * (j + 1) for j in range(dim)])

    yfull   = np.empty(dim)
    tmpfull = np.empty(dim)
    yloc    = np.empty(max(nloc, 1))
    tmploc  = np.empty(max(nloc, 1))
    K1 = np.empty(max(nloc, 1))
    K2 = np.empty(max(nloc, 1))
    K3 = np.empty(max(nloc, 1))
    K4 = np.empty(max(nloc, 1))

    if myrank == 0:
        print("Система ОДУ, РК4 (Python+MPI): dim = %d, M = %d, процессов = %d"
              % (dim, nsum, nprocs))

    if myrank == 0:
        print("\nТест 1: с точным решением")
    total_test1 = adaptive_run(0, eps)

    if myrank == 0:
        print("\nТест 2: со сложной нелинейной правой частью")
    total_test2 = adaptive_run(1, eps)

    if myrank == 0:
        print("\nвремя теста 1 = %.4f c, время теста 2 = %.4f c" % (total_test1, total_test2))

if __name__ == "__main__":
    main()
