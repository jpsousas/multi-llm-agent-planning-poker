"""
Avalia o efeito da limpeza + orçamento de tokens, imprimindo SÓ números agregados
(nenhum trecho de texto, título ou ID). Seguro para dados confidenciais.

Por padrão mede as issues VÁLIDAS (mesmo filtro do pipeline: src.sis_astros.carregar_sis_astros).
Com --todas-linhas, mede todas as linhas do CSV, inclusive as que o pipeline descarta.

Uso (na raiz do projeto):
    python -m scripts.avaliar_limpeza                                   # CSV do config.py, 873 issues válidas
    python -m scripts.avaliar_limpeza --orcamento-exemplo 2500 -k 3
    python -m scripts.avaliar_limpeza outro.csv --todas-linhas --col-desc Description
"""
import argparse

import pandas as pd

from src.limpeza_texto import contar_tokens, limpar_descricao, preparar_descricao, truncar_para_orcamento
import src.limpeza_texto as lt


def percentis(s: pd.Series) -> str:
    q = s.quantile([.5, .75, .9, .95, .99])
    return " ".join(f"p{int(p * 100)}={int(round(v))}" for p, v in q.items()) + f" máx={int(s.max())}"


def carregar_textos(a) -> list:
    if a.todas_linhas:
        if not a.csv:
            from src.sis_astros import resolver_caminho
            a.csv = str(resolver_caminho(None))
        df = pd.read_csv(a.csv, sep=None, engine="python", dtype=str, keep_default_na=False, encoding="utf-8-sig")
        return df[a.col_desc].tolist()
    from src.sis_astros import carregar_sis_astros
    return [it.get("Description", "") for it in carregar_sis_astros(a.csv)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default=None, help="CSV (padrão: o definido em src/config.py)")
    ap.add_argument("--col-desc", default="Description", help="coluna da descrição (só com --todas-linhas)")
    ap.add_argument("--todas-linhas", action="store_true",
                    help="mede todas as linhas do CSV, sem o filtro de issues válidas do pipeline")
    ap.add_argument("--orcamento-exemplo", type=int, default=2500, help="tokens máximos por exemplo recuperado")
    ap.add_argument("--orcamento-alvo", type=int, default=0,
                    help="tokens máximos da issue alvo (0 = sem teto, como no pipeline)")
    ap.add_argument("-k", type=int, default=3, help="nº de exemplos recuperados")
    ap.add_argument("--sem-limpeza", action="store_true",
                    help="mede o truncamento sobre o texto ORIGINAL (LIMPAR_TEXTO=0), sem a limpeza determinística")
    a = ap.parse_args()

    textos = carregar_textos(a)
    usa_tok = bool(lt.contar_tokens("teste") is not None and lt._tokenizador)
    print(f"\nIssues: {len(textos)} ({'todas as linhas do CSV' if a.todas_linhas else 'válidas, filtro do pipeline'})"
          f" | contagem de tokens: "
          f"{'tokenizador Qwen3' if usa_tok else f'estimativa (caracteres/{lt.CARACTERES_POR_TOKEN:g}, conservadora)'}")
    if not usa_tok:
        import os
        print("  ATENÇÃO: o tokenizador do Qwen3 não foi usado "
              f"(TOKENIZADOR={os.getenv('TOKENIZADOR')!r}, possivelmente vindo do .env). "
              "Para números exatos, rode com TOKENIZADOR=qwen3 no ambiente.")

    antes = pd.Series([contar_tokens(t) for t in textos])
    metas, apos = [], []
    for t in textos:
        m = {}
        apos.append(contar_tokens(limpar_descricao(t, meta=m)))
        metas.append(m)
    apos = pd.Series(apos)
    mm = pd.DataFrame(metas)

    print("\nTokens por descrição")
    print("  original ......... ", percentis(antes))
    print("  após limpeza ..... ", percentis(apos))
    print(f"  redução total: {(1 - apos.sum() / max(antes.sum(), 1)) * 100:.1f}% dos tokens no total")

    print("\nOperações da limpeza (nº de issues afetadas / total de ocorrências)")
    for col, nome in [("blocos_omitidos", "blocos de código/log encurtados"),
                      ("linhas_omitidas", "linhas omitidas desses blocos"),
                      ("urls", "links/URLs -> [link]"),
                      ("imagens", "imagens -> [imagem]"),
                      ("tokens_longos", "tokens longos encurtados")]:
        serie = mm[col] if col in mm else pd.Series([0] * len(mm))
        print(f"  {nome:<36}{int((serie > 0).sum()):>5} issues / {int(serie.sum()):>6}")

    orcamentos = [("exemplo (teto, antes do ajuste dinâmico)", a.orcamento_exemplo)]
    if a.orcamento_alvo > 0:
        orcamentos.append(("alvo", a.orcamento_alvo))
    for nome, orc in orcamentos:
        if a.sem_limpeza:
            prep = []
            for t in textos:
                pronto, trunc = truncar_para_orcamento((t or "").replace("\r\n", "\n").strip(), orc)
                prep.append({"truncado": int(trunc), "tokens_final": contar_tokens(pronto)})
            rotulo = "truncadas (texto original, sem limpeza)"
        else:
            prep = [preparar_descricao(t, orc)[1] for t in textos]
            rotulo = "truncadas após a limpeza"
        pm = pd.DataFrame(prep)
        print(f"\nOrçamento de {orc} tokens ({nome})")
        print(f"  {rotulo}: {int(pm['truncado'].sum())} issues ({pm['truncado'].mean() * 100:.1f}%)")
        print("  tokens finais:", percentis(pm["tokens_final"]))

    if a.orcamento_alvo > 0:
        pior = a.orcamento_alvo + a.k * a.orcamento_exemplo
        print(f"\nPrompt de descrições, pior caso com k={a.k}: {pior} tokens "
              f"(alvo {a.orcamento_alvo} + {a.k} x {a.orcamento_exemplo}), sem contar persona, instruções e debate.")
    else:
        print("\nAlvo sem teto (como no pipeline): o orçamento real de cada exemplo é min(teto, (contexto - reserva - "
              "tokens do alvo) / k); veja scripts.verificar_contexto para o pior caso por issue.")


if __name__ == "__main__":
    main()
