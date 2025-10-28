# mva_fechado.py
# Algoritmo MVA fechado exato (rede fechada com centros M/M/1) e aproximado (Schweitzer).
# - Tabela por iteração (tempos de resposta, throughput e comprimentos de fila)
# - Gráfico 1: Throughput vs. população
# - Gráfico 2: Tempo de resposta do sistema vs. população


from typing import List, Dict, Optional
import argparse
import math

from matplotlib import pyplot as plt
# import matplotlib.pyplot as plt


def mva_fechado_exato(
    N: int,
    S: List[float],
    V: List[float],
    Z: float,
    nomes: List[str],
) -> List[Dict]:
    """
    Implementa o MVA fechado exato para centros M/M/1, FCFS.
    Entradas:
      - N: população total (clientes na rede)
      - S[i]: tempo de serviço médio por visita no centro i
      - V[i]: visitas médias ao centro i por ciclo
      - Z: think time (centro de atraso externo)
      - nomes[i]: nome do centro i
    Saída:
      - history: lista com um dicionário por iteração n=1..N:
          {
            'n': n,
            'R_i': [R_i(n) ...],
            'R_sys': R(n),
            'X': X_0(n),
            'N_i': [N_i(n) ...]
          }
    Fórmulas:
      - R_i(n) = S_i * (1 + N_i(n-1))               (centro M/M/1)
      - R(n)   = sum_i V_i * R_i(n)
      - X(n)   = n / (Z + R(n))
      - N_i(n) = X(n) * V_i * R_i(n)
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
    N_i_init: Optional[List[float]] = None,
) -> Dict:
    """
    MVA fechado aproximado (Schweitzer) para centros M/M/1, FCFS.
    Retorna dicionário com solução final e metadados de convergência.
    Se N_i_init for dado, usa como chute inicial (acelera séries em n=1..N).
    """
    K = len(S)
    assert K == len(V) == len(nomes), "S, V e nomes precisam ter o mesmo tamanho."
    if N <= 0:
        return {
            "N": N, "R_i": [0.0] * K, "R_sys": 0.0, "X": 0.0, "N_i": [0.0] * K,
            "iters": 0, "err": 0.0, "converged": True
        }

    # Inicialização: N_i = N/K ou chute fornecido
    if N_i_init is not None and len(N_i_init) == K:
        N_i = N_i_init[:]
    else:
        N_i = [N / K] * K  # Substui o FOR inicial
    alpha = (N - 1.0) / N  # fator de auto-exclusão

    err = float("inf")
    it = 0
    while err > eps and it < max_iter:
        it += 1
        # Tempos de resposta por centro com aproximação de Schweitzer
        R_i = [S[i] * (1.0 + alpha * N_i[i]) for i in range(K)]
        # Tempo de resposta do sistema
        R_sys = sum(V[i] * R_i[i] for i in range(K))
        # Throughput do sistema
        X = N / (Z + R_sys)
        # Ocupações médias por centro (próxima iteração)
        N_i_new = [X * V[i] * R_i[i] for i in range(K)]
        # Erro de ponto fixo
        err = max(abs(N_i_new[i] - N_i[i]) for i in range(K))
        N_i = N_i_new

    converged = err <= eps
    return {
        "N": N,
        "R_i": R_i,
        "R_sys": R_sys,
        "X": X,
        "N_i": N_i,
        "iters": it,
        "err": err,
        "converged": converged,
    }

def mva_fechado_aproximado_hist(
    N_max: int,
    S: List[float],
    V: List[float],
    Z: float,
    nomes: List[str],
    eps: float = 1e-8,
    max_iter: int = 10000,
) -> List[Dict]:
    """
    Executa o MVA aproximado para n=1..N_max e devolve history compatível com imprimir_tabela/plotar.
    Usa warm‑start do N_i anterior escalado para acelerar.
    """
    history: List[Dict] = []
    N_i_warm: Optional[List[float]] = None
    for n in range(1, N_max + 1):
        res = mva_fechado_aproximado(
            N=n, S=S, V=V, Z=Z, nomes=nomes, eps=eps, max_iter=max_iter, N_i_init=N_i_warm
        )
        history.append({"n": n, "R_i": res["R_i"], "R_sys": res["R_sys"], "X": res["X"], "N_i": res["N_i"]})
        # warm‑start para o próximo n: aproximação proporcional
        N_i_warm = [ni * (n + 1) / max(n, 1) for ni in res["N_i"]]
    return history

def imprimir_tabela(history: List[Dict], nomes: List[str], out_txt: str = "tabela_mva.txt") -> None:
    """Imprime uma tabela semelhante à da imagem e salva em .txt."""
    if not history:
        msg = "Sem dados para exibir."
        print(msg)
        try:
            with open(out_txt, "w", encoding="utf-8", newline="\n") as f:
                f.write(msg + "\n")
        except Exception:
            pass
        return

    w_iter = 6
    w_num = 10

    # Cabeçalho
    head_cols_resp = " | ".join([f"{nome:^{w_num}}" for nome in nomes] + [f"{'Sistema':^{w_num}}"])
    head_cols_filas = " | ".join([f"{nome:^{w_num}}" for nome in nomes])
    header = f"{'Iter':>{w_iter}} | {head_cols_resp} | {'Throughput':^{w_num}} | {head_cols_filas}"
    sep = "-" * (w_iter + 3 + len(head_cols_resp) + 3 + w_num + 3 + len(head_cols_filas))

    # Constrói linhas
    lines = [header, sep]
    for row in history:
        n = row["n"]
        R_i = row["R_i"]
        R_sys = row["R_sys"]
        X = row["X"]
        N_i = row["N_i"]

        r_vals = " | ".join([f"{v:>{w_num}.3f}" for v in R_i] + [f"{R_sys:>{w_num}.3f}"])
        q_vals = " | ".join([f"{v:>{w_num}.3f}" for v in N_i])
        lines.append(f"{n:>{w_iter}d} | {r_vals} | {X:>{w_num}.3f} | {q_vals}")

    # Imprime no console
    for ln in lines:
        print(ln)

    # Salva no arquivo .txt
    try:
        with open(out_txt, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")
        print(f"\nTabela salva em {out_txt}")
    except OSError as e:
        print(f"\nAviso: não foi possível salvar em {out_txt}: {e}")

def imprimir_tabela_aproximada(res: Dict, nomes: List[str], out_txt: str = "tabela_mva_aprox.txt") -> None:
    """Imprime e salva a tabela final do MVA aproximado."""
    if not res:
        print("Sem dados para exibir.")
        return

    w_iter = 6  # largura (em caracteres) da coluna do índice da linha
    w_num = 10  # largura (em caracteres) para cada coluna numérica da tabela

    head_cols_resp = " | ".join([f"{nome:^{w_num}}" for nome in nomes] + [f"{'Sistema':^{w_num}}"])
    head_cols_filas = " | ".join([f"{nome:^{w_num}}" for nome in nomes])
    header = f"{'N':>{w_iter}} | {head_cols_resp} | {'Throughput':^{w_num}} | {head_cols_filas}"
    sep = "-" * (w_iter + 3 + len(head_cols_resp) + 3 + w_num + 3 + len(head_cols_filas))

    R_i = res["R_i"]
    R_sys = res["R_sys"]
    X = res["X"]
    N_i = res["N_i"]

    r_vals = " | ".join([f"{v:>{w_num}.3f}" for v in R_i] + [f"{R_sys:>{w_num}.3f}"])
    q_vals = " | ".join([f"{v:>{w_num}.3f}" for v in N_i])
    line = f"{res['N']:>{w_iter}d} | {r_vals} | {X:>{w_num}.3f} | {q_vals}"

    lines = [header, sep, line, f"(iters={res['iters']}, err={res['err']:.2e}, converged={res['converged']})"]

    for ln in lines:
        print(ln)

    try:
        with open(out_txt, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")
        print(f"\nTabela salva em {out_txt}")
    except OSError as e:
        print(f"\nAviso: não foi possível salvar em {out_txt}: {e}")

def plotar(history: List[Dict], modo: str) -> None:
    """Gera e salva os dois gráficos solicitados, incluindo o modo no título e no nome do arquivo."""
    if not history:
        return

    n_vals = [row["n"] for row in history]
    x_vals = [row["X"] for row in history]
    r_sys_vals = [row["R_sys"] for row in history]

    # Gráfico de Throughput
    plt.figure(figsize=(7, 4))
    plt.plot(n_vals, x_vals, marker="o")
    plt.title(f"Throughput do sistema (X) vs. população (N) [{modo}]")
    plt.xlabel("N (clientes)")
    plt.ylabel("X (throughput)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"throughput_{modo}.png", dpi=150)

    # Gráfico de Tempo de Resposta do Sistema
    plt.figure(figsize=(7, 4))
    plt.plot(n_vals, r_sys_vals, color="tab:red", marker="s")
    plt.title(f"Tempo de resposta do sistema (R) vs. população (N) [{modo}]")
    plt.xlabel("N (clientes)")
    plt.ylabel("R (tempo)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"tempo_resposta_{modo}.png", dpi=150)

    plt.show()

def executar_conforme_modo(args, nomes_default=None):
    modo = args.modo  # "exato" ou "aprox"

    if modo == "exato":
        history = mva_fechado_exato(N=args.N, S=args.S, V=args.V, Z=args.Z, nomes=args.nomes)
        out_txt = f"tabela_mva_{modo}.txt"  # -> 'tabela_mva_exato.txt'
        imprimir_tabela(history, args.nomes, out_txt=out_txt)
        plotar(history, modo=modo)
        print("\nModo exato concluído.")
    else:
        if getattr(args, "serie", False):
            history = mva_fechado_aproximado_hist(
                N_max=args.N, S=args.S, V=args.V, Z=args.Z, nomes=args.nomes,
                eps=args.eps, max_iter=args.max_iter
            )
            out_txt = f"tabela_mva_{modo}.txt"  # -> 'tabela_mva_aprox.txt'
            imprimir_tabela(history, args.nomes, out_txt=out_txt)
            plotar(history, modo=modo)
            print("\nModo aproximado (série) concluído.")
        else:
            res = mva_fechado_aproximado(
                N=args.N, S=args.S, V=args.V, Z=args.Z, nomes=args.nomes,
                eps=args.eps, max_iter=args.max_iter
            )
            out_txt = f"tabela_mva_{modo}.txt"  # -> 'tabela_mva_aprox.txt'
            imprimir_tabela_aproximada(res, args.nomes, out_txt=out_txt)
            hist = [{"n": args.N, "R_i": res["R_i"], "R_sys": res["R_sys"], "X": res["X"], "N_i": res["N_i"]}]
            plotar(hist, modo=modo)
            print("\nModo aproximado concluído.")


def main():
    # Exemplo padrão (edite conforme seu caso)
    # Estes valores seguem a estrutura da tabela da imagem: 3 centros (CPU, Disco A, Disco B)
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
    parser.add_argument("--modo", choices=["exato", "aprox"], default="exato", help="Escolhe o algoritmo.")
    parser.add_argument("--serie", action="store_true", help="No modo aprox, calcula para n=1..N e imprime tabela/curvas.")
    parser.add_argument("--eps", type=float, default=1e-8, help="Tolerância de convergência (aprox).")
    parser.add_argument("--max_iter", type=int, default=10000, help="Iterações máximas (aprox).")
    args = parser.parse_args()

    if not (len(args.S) == len(args.V) == len(args.nomes)):
        raise ValueError("S, V e nomes precisam ter o mesmo tamanho.")

    executar_conforme_modo(args)

    # history = mva_fechado_exato(
    #     N=args.N,
    #     S=args.S,
    #     V=args.V,
    #     Z=args.Z,
    #     nomes=args.nomes,
    # )
    #
    # imprimir_tabela(history, args.nomes)
    # plotar(history)



if __name__ == "__main__":
    main()
