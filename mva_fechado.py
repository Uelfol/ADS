from typing import List, Dict, Optional
import argparse
import math
import pandas as pd

from matplotlib import pyplot as plt



def mva_fechado_exato(
    N: int,
    S: List[float],
    V: List[float],
    Z: float,
    nomes: List[str],
) -> List[Dict]:
    """
    Implementa o MVA fechado exato.
    Retorna histórico por iteração (lista de dicionários).
    """
    K = len(S)
    assert K == len(V) == len(nomes), "S, V e nomes precisam ter o mesmo tamanho."
    if N <= 0:
        return []

    # N_i(0) = 0
    N_i = [0.0] * K  # Substitui o FOR inicial
    history: List[Dict] = []

    for n in range(1, N + 1):
        # 1) Tempos de resposta por centro no estado com n-1 clientes
        R_i = [S[i] * (1.0 + N_i[i]) for i in range(K)]

        # 2) Tempo de resposta do sistema
        R_sys = sum(V[i] * R_i[i] for i in range(K))

        # 3) Throughput do sistema
        X = n / (Z + R_sys)

        # 4) Novas ocupações médias por centro
        N_i = [X * V[i] * R_i[i] for i in range(K)]

        history.append(
            {
                "n": n,
                "R_i": R_i,
                "R_sys": R_sys,
                "X": X,
                "N_i": N_i,
            }
        )

    return history

def mva_fechado_aproximado(
    N: int,
    S: List[float],
    V: List[float],
    Z: float,
    nomes: List[str],
    eps: float = 1e-8,
    max_iter: int = 10000,
) -> List[Dict]:
    """
    Algoritmo MVA aproximado (Schweitzer).
    Retorna histórico por iteração (lista de dicionários).
    """
    K = len(S)
    assert K == len(V) == len(nomes), "Listas S, V e nomes devem ter mesmo tamanho."
    if N <= 0:
        return []

    # Inicialização: N_i = N / K
    N_i = [N / K] * K

    history: List[Dict] = []
    alpha = (N - 1.0) / N  # (N-1)/N

    err = math.inf
    it = 0

    while err > eps and it < max_iter:
        it += 1

        # FOR i=1 TO K: R_i = S_i * (1 + (N-1)/N * N_i)
        R_i = [S[i] * (1.0 + alpha * N_i[i]) for i in range(K)]

        # R = sum_i R_i V_i
        R_sys = sum(R_i[i] * V[i] for i in range(K))

        # X0 = N / (R + Z)
        X = N / (R_sys + Z)

        # Preparar novos N_i: N_i_new = X0 V_i R_i
        N_i_new = [X * V[i] * R_i[i] for i in range(K)]

        # Critério: max_i |N_i - X0 R_i V_i| = max_i |N_i - N_i_new|
        err = max(abs(N_i_new[i] - N_i[i]) for i in range(K))

        # Registrar histórico antes da atualização final
        history.append({
            "n": it,
            "R_i": R_i,
            "R_sys": R_sys,
            "X": X,
            "N_i": N_i_new,
            "err": err,
        })

        # Atualizar N_i
        N_i = N_i_new

    return history


def imprimir_tabela(history: List[Dict], nomes: List[str], out_csv: str = "tabela_mva.csv") -> None:
    """Imprime uma tabela no console e salva um CSV com pandas."""
    # Construir e salvar CSV
    cols_resp = [f"R_{nome}" for nome in nomes] + ["R_Sistema"]
    cols_filas = [f"N_{nome}" for nome in nomes]
    all_cols = ["Iter"] + cols_resp + ["Throughput"] + cols_filas

    if not history:
        print("Sem dados para exibir.")
        # Salva CSV vazio com cabeçalho
        pd.DataFrame(columns=all_cols).to_csv(out_csv, index=False, encoding="utf-8")
        print(f"\nCSV salvo em {out_csv}")
        return

    rows = []
    for row in history:
        n = row["n"]
        R_i = row["R_i"]
        R_sys = row["R_sys"]
        X = row["X"]
        N_i = row["N_i"]

        d = {"Iter": n, "R_Sistema": R_sys, "Throughput": X}
        for i, nome in enumerate(nomes):
            d[f"R_{nome}"] = R_i[i]
            d[f"N_{nome}"] = N_i[i]
        rows.append(d)

    df = pd.DataFrame(rows, columns=all_cols).round(4)
    df.to_csv(out_csv, index=False, encoding="utf-8")
    print(df.to_string(index=False))
    print(f"\nCSV salvo em {out_csv}")


    """Gera e salva os dois gráficos solicitados, incluindo o modo no título e no nome do arquivo."""
def plotar(history: List[Dict], modo: str, S: List[float], V: List[float], Z: float, N_total: int) -> None:
    """Plota X e R com limites assintóticos otimista e pessimista."""
    if not history or N_total <= 0:
        return

    # Demandas por centro e agregadas
    D_i = [V[i] * S[i] for i in range(len(S))]
    D_total = sum(D_i)
    D_max = max(D_i)

    # Grade de N para desenhar os limites
    n_grid = list(range(1, N_total + 1))

    # Limites para Throughput
    x_opt = [n / (Z + (D_total)) for n in n_grid]      # otimista
    x_pes = [1.0 / D_max for _ in n_grid]            # pessimista

    # Limites para Tempo de Resposta
    r_opt = [D_total for _ in n_grid]                # otimista
    r_pes = [n * D_max - Z for n in n_grid]          # pessimista (assíntote)

    # Detectar se o histórico é uma série 1..N (modo exato) ou apenas iterações (modo aprox)
    is_serie = len(history) == N_total and history[0].get("n", None) == 1 and history[-1].get("n", None) == N_total

    n_vals = [row["n"] for row in history]
    x_vals = [row["X"] for row in history]
    r_sys_vals = [row["R_sys"] for row in history]

    # Gráfico de Throughput
    plt.figure(figsize=(7, 4))
    # Limites assintóticos
    if is_serie:
        plt.plot(n_grid, x_opt, "g-", label="X otimista N/(Z+D)")
        plt.plot(n_grid, x_pes, "r-", label="X pessimista 1/D_max")
    plt.plot(n_vals, x_vals, marker="o", color="tab:blue", label=f"X [{modo}]")

    plt.title(f"Throughput do sistema (X) vs. população (N) [{modo}]")
    plt.xlabel("N (clientes)")
    plt.ylabel("X (throughput)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"throughput_{modo}.png", dpi=150)

    # Gráfico de Tempo de Resposta do Sistema
    plt.figure(figsize=(7, 4))

    if is_serie:
        # Limites assintóticos
        plt.plot(n_grid, r_opt, "g-", label="R otimista D")
        plt.plot(n_grid, r_pes, "r-", label="R pessimista N·D_max - Z")

    plt.plot(n_vals, r_sys_vals, color="tab:blue", marker="s", label=f"R [{modo}]")
    plt.title(f"Tempo de resposta do sistema (R) vs. população (N) [{modo}]")
    plt.xlabel("N (clientes)")
    plt.ylabel("R (tempo)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"tempo_resposta_{modo}.png", dpi=150)

    plt.show()

def executar_conforme_modo(args, nomes_default=None):
    modo = args.modo  # "exato" ou "aprox"

    if modo == "exato":
        history = mva_fechado_exato(N=args.N, S=args.S, V=args.V, Z=args.Z, nomes=args.nomes)
    else:
        history = mva_fechado_aproximado(
            N=args.N, S=args.S, V=args.V, Z=args.Z, nomes=args.nomes,
            eps=args.eps, max_iter=args.max_iter
        )

    out_csv = f"tabela_mva_{modo}.csv"
    imprimir_tabela(history, args.nomes, out_csv=out_csv)
    # Passar S, V, Z e N para desenhar limites assintóticos
    plotar(history, modo=modo, S=args.S, V=args.V, Z=args.Z, N_total=args.N)
    print(f"\nModo {modo} concluído.")


def main():
    nomes_default = ["CPU", "Disco A", "Disco B"]
    # S_default = [0.125, 0.300, 0.200]   # tempos de serviço por visita (segundos)
    S_default = [0.125, 0.300, 0.200]   # tempos de serviço por visita (segundos)
    # V_default = [1.0, 10.0, 2.0]        # visitas por ciclo (ajuste para seu roteamento)
    V_default = [16.0, 10.0, 5.0]        # visitas por ciclo (ajuste para seu roteamento)
    Z_default = 4.0                     # think time (segundos)
    N_default = 20                      # população total

    parser = argparse.ArgumentParser(description="MVA fechado exato (rede fechada M/M/1).")
    parser.add_argument("--N", type=int, default=N_default, help="População total.")
    parser.add_argument("--Z", type=float, default=Z_default, help="Think time.")
    parser.add_argument("--S", type=float, nargs="+", default=S_default, help="Tempos de serviço por visita.")
    parser.add_argument("--V", type=float, nargs="+", default=V_default, help="Visitas por ciclo.")
    parser.add_argument("--nomes", type=str, nargs="+", default=nomes_default, help="Nomes dos centros.")
    parser.add_argument("--modo", choices=["exato", "aprox"], default="aprox", help="Escolhe o algoritmo.")
    # parser.add_argument("--eps", type=float, default=1e-8, help="Tolerância de convergência (aprox).")
    parser.add_argument("--eps", type=float, default=0.01, help="Tolerância de convergência (aprox).")
    parser.add_argument("--max_iter", type=int, default=10000, help="Iterações máximas (aprox).")
    args = parser.parse_args()

    if not (len(args.S) == len(args.V) == len(args.nomes)):
        raise ValueError("S, V e nomes precisam ter o mesmo tamanho.")

    executar_conforme_modo(args)



if __name__ == "__main__":
    main()
