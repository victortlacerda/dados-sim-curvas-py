"""Gera o banco de estacas sob carga horizontal (p-y) rotulado.

Uso: python gerar_banco.py --n 5000 --semente 2026 --nucleos 0   (0 = todos os núcleos)

Saídas em saida/: casos.csv, camadas.csv, diagramas.npz, log_execucao.txt
"""
import argparse

from py_sim.banco import gerar_banco


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=5000, help="número de casos (padrão 5000)")
    ap.add_argument("--semente", type=int, default=2026)
    ap.add_argument("--nucleos", type=int, default=0, help="0 = todos")
    ap.add_argument("--saida", default="saida")
    a = ap.parse_args()
    print(f"Gerando {a.n} casos (semente {a.semente})...")
    gerar_banco(a.n, a.semente, a.saida, nucleos=a.nucleos or None)
    print(f"Pronto. Arquivos em {a.saida}/")


if __name__ == "__main__":
    main()
