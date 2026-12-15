"""
scripts/preparar_kappa.py
=========================
Materiais da H6 (análise qualitativa das justificativas CoT + Kappa de Cohen).

Modo 1 — preparar (padrão):
    python -m scripts.preparar_kappa --modelo <nome usado no runner> --contexto rag

    Gera em results/h6/:
      chave_mestra.csv        -> TUDO (GT, consenso, ΔSP, papel, grupo...). Fica só com você.
      avaliador_A.xlsx        -> planilha CEGA, com listas suspensas, para o avaliador A
      avaliador_B.xlsx        -> idem, para o avaliador B (mesmas unidades, mesma ordem)
      exemplos_codebook.csv   -> 2 sessões FORA da amostra (1 unânime na R1 + 1 com debate)
                                 para ilustrar o codebook. Não entram no Kappa.

Modo 2 — Kappa (depois que os avaliadores devolverem as planilhas):
    python -m scripts.preparar_kappa --kappa results/h6/avaliador_A.xlsx results/h6/avaliador_B.xlsx

    Calcula o Kappa do fator principal e gera results/h6/consenso.csv (divergências + casos
    Outro concordantes) para a reunião de consenso.

Modo 3 — revisar a máscara sem ver GT/consenso:
    python -m scripts.preparar_kappa --revisar-mascara

Modo 4 — consolidar (depois da reunião, com consenso.csv preenchido):
    python -m scripts.preparar_kappa --consolidar avaliador_A.xlsx avaliador_B.xlsx consenso.csv

    Gera results/h6/h6_final.csv (fator final por justificativa + grupo, rodada, papel, ΔSP)
    e imprime as distribuições por grupo, papel e rodada.
"""

import argparse
import os
import re
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from src.analysis import (
    COND_SIM_ESP,
    carregar_resultados,
    classificar_encerramento,
    gerar_amostra_h6,
    por_condicao,
)

SAIDA = Path("results/h6")
SEED_AMOSTRA = 42      # a mesma de gerar_amostra_h6: não altere, é a amostra da metodologia
SEED_ORDEM = 2026      # embaralha a ordem das sessões na planilha dos avaliadores
SEED_EXEMPLOS = 7      # sorteio das 2 sessões de exemplo, fora da amostra

CATEGORIAS = [
    "Complexidade técnica",
    "Volume de trabalho",
    "Incerteza e risco",
    "Outro / não identificável",
]
SECUNDARIAS = {
    "sec_complexidade": "Complexidade técnica",
    "sec_volume": "Volume de trabalho",
    "sec_incerteza": "Incerteza e risco",
}
DUVIDA = "dúvida?"   # 1 = o avaliador ficou em dúvida na escolha do fator principal
BINARIAS = [*SECUNDARIAS, DUVIDA]
BINARIO = ["0", "1"]          # fatores secundários: 1 = presente, 0 = ausente (vem preenchido com 0)
_PRESENTE = {"1", "1.0", "sim", "true", "verdadeiro", "x"}   # aceita também caixas de seleção do Excel/Sheets
EDITAVEIS = ["fator_principal", "sec_complexidade", "sec_volume", "sec_incerteza", DUVIDA,
             "trecho_evidencia", "observacoes"]


# ------------------------------------------------------------------------------
# Escrita: sobrescreve sem precisar apagar a pasta
# ------------------------------------------------------------------------------

def _escrever(caminho: Path, gravar) -> None:
    """
    Grava num arquivo temporário e troca pelo definitivo (os.replace), então rodar de novo
    sempre sobrescreve, e uma falha no meio não deixa arquivo pela metade. Se o Windows
    recusar (arquivo aberto no Excel), avisa qual fechar.
    """
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_name(f".{caminho.stem}.tmp{caminho.suffix}")
    try:
        gravar(tmp)
        os.replace(tmp, caminho)
    except PermissionError:
        if tmp.exists():
            tmp.unlink()
        raise SystemExit(f"[ERRO] Não consegui sobrescrever {caminho}: feche o arquivo (Excel?) e rode de novo.")


def _csv(df: pd.DataFrame, caminho: Path, **kw) -> None:
    _escrever(caminho, lambda t: df.to_csv(t, encoding="utf-8-sig", **kw))


_ID_UNIDADE = re.compile(r"^S\d+-R\d+-A\d+$")


def _so_unidades(d: pd.DataFrame) -> pd.DataFrame:
    """Descarta linhas que não são unidades de codificação (rodapé de progresso, linhas vazias)."""
    if "id_unidade" not in d:
        return d
    return d[d["id_unidade"].fillna("").astype(str).str.strip().str.match(_ID_UNIDADE)]


def _tem_codificacao(caminho: Path) -> bool:
    """True se a planilha de um avaliador já tem alguma célula de codificação preenchida."""
    if not caminho.exists():
        return False
    try:
        d = _so_unidades(pd.read_excel(caminho, sheet_name="Codificacao", dtype=str))
    except Exception:
        return False
    cols = [c for c in EDITAVEIS if c in d.columns]
    if not cols:
        return False
    vals = d[cols].fillna("").apply(lambda c: c.str.strip().str.lower())
    return bool((~vals.isin(["", "0", "0.0", "false", "falso"])).any().any())


def _backup_planilhas_codificadas(caminhos: list) -> None:
    """Antes de sobrescrever, copia para results/h6/backup/<data-hora>/ as planilhas já codificadas."""
    codificadas = [c for c in caminhos if _tem_codificacao(c)]
    if not codificadas:
        return
    destino = SAIDA / "backup" / datetime.now().strftime("%Y%m%d-%H%M%S")
    destino.mkdir(parents=True, exist_ok=True)
    for c in codificadas:
        shutil.copy2(c, destino / c.name)
        print(f"[AVISO] {c.name} já tinha codificação: cópia salva em {destino / c.name}")

# Máscara: esconde do avaliador a autoidentificação do papel e o valor votado, sem tocar no
# conteúdo técnico ("o frontend precisa de 3 telas" fica como está). O texto original segue
# na chave mestra. Revise a coluna justificativa_mascarada antes de enviar as planilhas.
_SENIOR = r"(?:\s+s[êe]nior)?"
_PAPEIS = (r"(?:(?:analista(?:\s+de\s+(?:qualidade|testes))?(?:\s*\(QA\))?)|QA|tester|testador[a]?|"
           r"(?:(?:desenvolvedor(?:\(a\)|a)?|dev|engenheir[oa])\s+(?:de\s+)?)?(?:back-?\s?end|front-?\s?end))"
           + _SENIOR)
_ARTIGO = r"(?:(?:o|a|um|uma|um\(a\))\s+)?"
_MASCARAS = [
    # "Eu como QA", "Como desenvolvedor(a) Backend sênior", "Enquanto analista de qualidade (QA)"
    (re.compile(r"\b(?:eu\s+)?(?:como|enquanto|sendo)\s+" + _ARTIGO + r"(?:agente\s+)?(?:de\s+)?" + _PAPEIS + r"(?!\w)",
                re.I), "Como [PAPEL]"),
    # "Sou um(a) analista sênior", "sou o desenvolvedor Frontend"
    (re.compile(r"\bsou\s+" + _ARTIGO + r"(?:agente\s+)?(?:de\s+)?" + _PAPEIS + r"(?!\w)", re.I), "Sou [PAPEL]"),
    # "Na minha perspectiva de Backend", "minha perspectiva é a de um(a) desenvolvedor(a) Frontend"
    (re.compile(r"\b(vis[ãa]o|perspectiva|[óo]tica|ponto\s+de\s+vista)\s+(?:é\s+a\s+)?(?:de|do|da)\s+"
                + _ARTIGO + r"(?:agente\s+)?" + _PAPEIS + r"(?!\w)", re.I), r"\1 de [PAPEL]"),
    # números por extenso da escala, com ou sem algarismo antes: "cinco horas", "13 (treze) horas"
    (re.compile(r"\b(?:\d+\s*\(\s*)?(?:uma?|duas|dois|tr[êe]s|cinco|oito|treze|vinte\s+e\s+uma?|"
                r"trinta\s+e\s+quatro|cinquenta\s+e\s+cinco)(?:\s*\))?\s+(?:horas?|pontos?|story\s*points?)\b",
                re.I), "[N] h"),
    # intervalos: "entre 3 e 5 horas", "8 a 13 h", "5-8 SP"
    (re.compile(r"\b\d+(?:[.,]\d+)?\s*(?:h|horas?)?\s*(?:a|e|ou|até|-|–)\s*\d+(?:[.,]\d+)?\s*"
                r"(?:horas?|hrs?|h|SP|story[\s-]*points?|pontos?)\b", re.I), "[N] a [N] h"),
    # valores com unidade: "3SP", "8 story points", "5 pontos", "8 horas", "13h"
    (re.compile(r"\b\d+(?:[.,]\d+)?\s*(?:SP|story[\s-]*points?|pontos?(?:\s+de\s+hist[óo]ria)?)\b", re.I),
     "[N] SP"),
    (re.compile(r"\b\d+(?:[.,]\d+)?\s*(?:horas?|hrs?|h)\b", re.I), "[N] h"),
    # valores depois de substantivos de voto: "valor de 5", "lance de 8", "estimativa: 13"
    (re.compile(r"\b(valor|lance|estimativa|voto|pontua[çc][ãa]o)(\s*(?:de|em|para|:|=|é|foi)\s*)"
                r"\d+(?:[.,]\d+)?\b", re.I), r"\1\2[N]"),
    # valores depois de verbos de voto: "voto 3", "mantenho 13", "o colega votou 8"
    (re.compile(r"\b(vot(?:o|ei|ou|aram|amos|ar)|estim(?:o|ei|ou|ar)|atribu(?:o|í|iu|ir)|mantenho|mantive|"
                r"manteve|sugiro|sugeriu|proponho|propôs|minha\s+estimativa\s+(?:é|foi|de))"
                r"(\s+(?:em|o\s+valor\s+(?:de\s+)?|por|com)?\s*)\d+(?:[.,]\d+)?\b", re.I), r"\1\2[N]"),
]


def mascarar(texto: str) -> str:
    texto = "" if texto is None else str(texto)
    for padrao, troca in _MASCARAS:
        texto = padrao.sub(troca, texto)
    return texto


# Colunas que o avaliador vê (nada de GT, consenso, ΔSP, papel ou grupo da sessão)
COLUNAS_AVALIADOR = [
    "id_unidade", "sessao", "rodada", "agente", "titulo_issue", "justificativa",
    "fator_principal", *SECUNDARIAS, "trecho_evidencia", DUVIDA, "observacoes",
]
LARGURAS = {
    "id_unidade": 12, "sessao": 8, "rodada": 7, "agente": 8, "titulo_issue": 30,
    "justificativa": 80, "fator_principal": 24, "sec_complexidade": 14, "sec_volume": 12,
    "sec_incerteza": 13, "trecho_evidencia": 40, DUVIDA: 10, "observacoes": 30,
}

INSTRUCOES = [
    "INSTRUÇÕES",
    "",
    "1. Leia o codebook antes de começar. Codifique sozinho(a), sem consultar o outro avaliador.",
    "2. Cada linha é UMA justificativa (unidade de codificação). Codifique todas as linhas.",
    "3. fator_principal: escolha UMA categoria — o fator que o agente usa para justificar o valor.",
    "4. sec_*: troque o 0 por 1 em cada OUTRO fator também argumentado (não repita o principal).",
    "   Um rótulo solto, sem explicação, não conta.",
    "   trecho_evidencia: copie o trecho curto da justificativa que motivou o fator principal.",
    "   dúvida?: troque o 0 por 1 se ficou em dúvida na escolha do fator principal.",
    "5. Use 'Outro / não identificável' quando nenhum fator do codebook se aplica. Explicar o motivo",
    "   em observacoes é opcional.",
    "6. As linhas da mesma sessão estão em ordem de rodada: justificativas da R2/R3 podem",
    "   responder aos colegas. Codifique o fator citado, não se o agente concordou ou não.",
    "7. Trechos como [PAPEL] e [N] SP foram mascarados de propósito: o papel do agente e o",
    "   valor votado não devem influenciar a codificação. Codifique o fator argumentado.",
    "8. Não altere as colunas id_unidade, sessao, rodada, agente, titulo_issue e justificativa.",
]


# ------------------------------------------------------------------------------
# Modo 1: preparar
# ------------------------------------------------------------------------------

def _anonimizar(amostra: pd.DataFrame, df_cond: pd.DataFrame) -> pd.DataFrame:
    """Sessões S01..S10 em ordem embaralhada; agentes A1..A3 dentro de cada sessão."""
    rng = np.random.default_rng(SEED_ORDEM)
    issues = list(dict.fromkeys(amostra["issue_id"]))
    ordem = list(rng.permutation(issues))
    mapa_sessao = {iid: f"S{k + 1:02d}" for k, iid in enumerate(ordem)}

    a = amostra.copy()
    a["sessao"] = a["issue_id"].map(mapa_sessao)
    a["agente_anon"] = ""
    for iid, g in a.groupby("issue_id"):
        mapa_ag = {ag: f"A{k + 1}" for k, ag in enumerate(sorted(g["agente"].unique()))}
        a.loc[g.index, "agente_anon"] = g["agente"].map(mapa_ag)

    titulos = df_cond.reindex(columns=["titulo"])["titulo"]
    a["titulo_issue"] = a["issue_id"].map(titulos).fillna("")
    a = a.sort_values(["sessao", "rodada", "agente_anon"]).reset_index(drop=True)
    a["id_unidade"] = [f"{s}-R{r}-{ag}" for s, r, ag in zip(a["sessao"], a["rodada"], a["agente_anon"])]
    a["justificativa_mascarada"] = a["justificativa"].map(mascarar)
    return a


def _planilha_avaliador(a: pd.DataFrame, caminho: Path, avaliador: str) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "Codificacao"

    visivel = pd.DataFrame({
        "id_unidade": a["id_unidade"], "sessao": a["sessao"], "rodada": a["rodada"],
        "agente": a["agente_anon"], "titulo_issue": a["titulo_issue"],
        "justificativa": a["justificativa_mascarada"],
    })
    for c in COLUNAS_AVALIADOR:
        if c not in visivel:
            visivel[c] = 0 if c in BINARIAS else ""

    ws.append(COLUNAS_AVALIADOR)
    for linha in visivel[COLUNAS_AVALIADOR].itertuples(index=False):
        ws.append(list(linha))

    n = len(visivel) + 1
    cab = Font(bold=True)
    preencher = PatternFill("solid", fgColor="FFF2CC")
    for j, c in enumerate(COLUNAS_AVALIADOR, start=1):
        letra = ws.cell(row=1, column=j).column_letter
        ws.cell(row=1, column=j).font = cab
        ws.column_dimensions[letra].width = LARGURAS[c]
        editavel = c in EDITAVEIS
        for i in range(2, n + 1):
            cel = ws.cell(row=i, column=j)
            cel.alignment = Alignment(wrap_text=True, vertical="top")
            if editavel:
                cel.fill = preencher
    ws.freeze_panes = "G2"

    # Rodapé de progresso: conta os fator_principal preenchidos (Excel e Google Sheets).
    # Fica fora das listas suspensas e é ignorado na leitura (_so_unidades).
    letra_fp = ws.cell(row=1, column=COLUNAS_AVALIADOR.index("fator_principal") + 1).column_letter
    total = len(visivel)
    linha_rodape = n + 2
    ws.cell(row=linha_rodape, column=1, value="Progresso").font = Font(bold=True)
    rot = ws.cell(row=linha_rodape, column=COLUNAS_AVALIADOR.index("justificativa") + 1,
                  value="Itens classificados (fator_principal preenchido):")
    rot.font = Font(bold=True)
    rot.alignment = Alignment(horizontal="right")
    cont = ws.cell(row=linha_rodape, column=COLUNAS_AVALIADOR.index("fator_principal") + 1,
                   value=f'=COUNTA({letra_fp}2:{letra_fp}{n})&" de {total}"')
    cont.font = Font(bold=True, size=12)
    cont.fill = PatternFill("solid", fgColor="E2EFDA")

    def _lista(coluna: str, opcoes: list) -> None:
        dv = DataValidation(type="list", formula1='"' + ",".join(opcoes) + '"', allow_blank=True,
                            showErrorMessage=True, errorTitle="Valor inválido",
                            error="Escolha um valor da lista.")
        letra = ws.cell(row=1, column=COLUNAS_AVALIADOR.index(coluna) + 1).column_letter
        dv.add(f"{letra}2:{letra}{n}")
        ws.add_data_validation(dv)

    _lista("fator_principal", CATEGORIAS)
    for c in BINARIAS:
        _lista(c, BINARIO)

    inst = wb.create_sheet("Instrucoes", 0)
    inst.append([f"Avaliador {avaliador}"])
    inst["A1"].font = Font(bold=True, size=13)
    for t in INSTRUCOES:
        inst.append([t])
    inst.append([""])
    inst.append(["Categorias do fator principal:"])
    for c in CATEGORIAS:
        inst.append([f"  • {c}"])
    inst.column_dimensions["A"].width = 100
    wb.active = 1
    _escrever(caminho, wb.save)


def _exemplos_codebook(df_cond: pd.DataFrame, ids_amostra: set) -> pd.DataFrame:
    """1 sessão unânime na R1 + 1 sessão com o maior nº de rodadas, ambas fora da amostra."""
    rng = np.random.default_rng(SEED_EXEMPLOS)
    fora = df_cond[~df_cond.index.isin(ids_amostra)]
    enc = fora["motivo_convergencia"].map(classificar_encerramento)

    escolhidos = []
    unanimes = sorted(fora.index[enc == "unanimidade_r1"])
    if unanimes:
        escolhidos.append(("exemplo_unanime_R1", rng.choice(unanimes)))
    r_max = int(fora["rodadas_usadas"].max()) if len(fora) else 0
    debate = sorted(fora.index[fora["rodadas_usadas"] == r_max]) if r_max > 1 else []
    if debate:
        escolhidos.append((f"exemplo_debate_R{r_max}", rng.choice(debate)))

    linhas = []
    for rotulo, iid in escolhidos:
        row = fora.loc[iid]
        for e in sorted(row["estimativas"], key=lambda e: (e["rodada"], e["agente"])):
            linhas.append({
                "exemplo": rotulo, "issue_id": iid, "titulo": row.get("titulo", ""),
                "ground_truth": row["ground_truth"], "consenso": row["predito"],
                "rodadas_usadas": int(row["rodadas_usadas"]), "rodada": e["rodada"],
                "agente": e["agente"], "papel": e["papel"], "story_points": e["story_points"],
                "justificativa": mascarar(e["justificativa"]),          # como o avaliador verá
                "justificativa_original": e["justificativa"],
            })
    return pd.DataFrame(linhas)


def preparar(args) -> None:
    df = carregar_resultados(args.padrao, modelo=args.modelo, modo_contexto=args.contexto,
                             projeto=args.projeto)
    if df.empty:
        raise SystemExit("Nenhum resultado encontrado: confira --padrao, --modelo e --contexto.")
    df_cond = por_condicao(df, COND_SIM_ESP)

    amostra = gerar_amostra_h6(df, condicao=COND_SIM_ESP, seed=SEED_AMOSTRA)
    if amostra.empty:
        raise SystemExit("Amostra vazia: a condição simultâneo especializado não tem dados.")
    a = _anonimizar(amostra, df_cond)

    planilhas = [SAIDA / f"avaliador_{av}.xlsx" for av in ("A", "B")]
    _backup_planilhas_codificadas(planilhas)
    chave = a[["id_unidade", "sessao", "issue_id", "grupo", "rodadas_usadas", "rodada", "agente",
               "agente_anon", "papel", "ground_truth", "consenso", "story_points", "delta_sp",
               "direcao_delta_sp", "delta_sp_total_agente", "titulo_issue", "justificativa",
               "justificativa_mascarada"]]
    _csv(chave, SAIDA / "chave_mestra.csv", index=False)
    for av, caminho in zip(("A", "B"), planilhas):
        _planilha_avaliador(a, caminho, av)

    exemplos = _exemplos_codebook(df_cond, set(amostra["issue_id"]))
    _csv(exemplos, SAIDA / "exemplos_codebook.csv", index=False)

    print(f"Amostra: {a['issue_id'].nunique()} sessões, {len(a)} justificativas "
          f"({a.groupby('grupo')['issue_id'].nunique().to_dict()})")
    alteradas = int((a["justificativa"] != a["justificativa_mascarada"]).sum())
    print(f"Máscara aplicada em {alteradas} de {len(a)} justificativas "
          f"(revise a coluna justificativa_mascarada da chave mestra).")
    print(f"Exemplos do codebook (fora da amostra): {[str(i) for i in exemplos['issue_id'].unique()]}")
    print(f"Arquivos em {SAIDA} — envie só avaliador_A.xlsx e avaliador_B.xlsx (+ codebook).")


# ------------------------------------------------------------------------------
# Modo 2: Kappa
# ------------------------------------------------------------------------------

def kappa_cohen(a: list, b: list) -> float:
    """κ = (po − pe) / (1 − pe), com pe pelas proporções marginais de cada avaliador."""
    a, b = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
    n = len(a)
    if n == 0:
        return float("nan")
    po = float(np.mean(a == b))
    pe = sum(float(np.mean(a == c)) * float(np.mean(b == c)) for c in set(a) | set(b))
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def _ler(caminho: str) -> pd.DataFrame:
    d = _so_unidades(pd.read_excel(caminho, sheet_name="Codificacao", dtype=str)).fillna("")
    for c in d.columns:
        d[c] = d[c].str.strip()
    return d.set_index("id_unidade")


def calcular_kappa(arq_a: str, arq_b: str) -> None:
    a, b = _ler(arq_a), _ler(arq_b)
    comuns = a.index.intersection(b.index)
    if len(comuns) != len(a) or len(comuns) != len(b):
        print(f"[AVISO] Unidades diferentes entre as planilhas: A={len(a)}, B={len(b)}, comuns={len(comuns)}")
    a, b = a.loc[comuns], b.loc[comuns]

    vazias = comuns[(a["fator_principal"] == "") | (b["fator_principal"] == "")]
    if len(vazias):
        print(f"[AVISO] {len(vazias)} unidade(s) sem fator principal (excluídas): {list(vazias)}")
    ok = comuns.difference(vazias)

    fa, fb = a.loc[ok, "fator_principal"].tolist(), b.loc[ok, "fator_principal"].tolist()
    k = kappa_cohen(fa, fb)
    concord = float(np.mean(np.array(fa) == np.array(fb)) * 100)
    print(f"\nFator principal: n = {len(ok)} | κ = {k:.3f} | concordância bruta = {concord:.1f}% "
          f"| divergências = {sum(x != y for x, y in zip(fa, fb))}")
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(pd.crosstab(pd.Series(fa, name="Avaliador A"), pd.Series(fb, name="Avaliador B")))

    if DUVIDA in a and DUVIDA in b:
        da = a.loc[ok, DUVIDA].str.lower().isin(_PRESENTE)
        db = b.loc[ok, DUVIDA].str.lower().isin(_PRESENTE)
        alguma = da | db
        print(f"\nDúvida: A marcou {int(da.sum())}, B marcou {int(db.sum())}, ao menos um: {int(alguma.sum())}")
        if 0 < alguma.sum() < len(ok):
            sem = ok[~alguma.to_numpy()]
            k_sem = kappa_cohen(a.loc[sem, "fator_principal"].tolist(), b.loc[sem, "fator_principal"].tolist())
            m = alguma.to_numpy()
            conc_d = float(np.mean(a.loc[ok, "fator_principal"].to_numpy()[m]
                                   == b.loc[ok, "fator_principal"].to_numpy()[m]) * 100)
            print(f"  κ sem os casos com dúvida (n = {len(sem)}) = {k_sem:.3f} | "
                  f"concordância nos casos com dúvida = {conc_d:.1f}%  (análise complementar; reporte o κ geral)")

    if SECUNDARIAS:
        print("\nFatores secundários (κ por categoria, presente = 1):")
    for col, nome in SECUNDARIAS.items():
        sa = a.loc[ok, col].str.lower().isin(_PRESENTE).tolist()
        sb = b.loc[ok, col].str.lower().isin(_PRESENTE).tolist()
        k_sec = kappa_cohen(sa, sb)
        nota = " (indefinido: ninguém marcou ou ambos marcaram tudo)" if np.isnan(k_sec) else ""
        print(f"  {nome:22s} κ = {k_sec:.3f} | A marcou {sum(sa)}, B marcou {sum(sb)}{nota}")

    # Para a reunião de consenso: as divergências + os casos em que os dois marcaram Outro
    # (estes já têm o fator decidido; falta só classificar o motivo).
    outro = CATEGORIAS[-1]
    fa_s, fb_s = a.loc[ok, "fator_principal"], b.loc[ok, "fator_principal"]
    div = ok[fa_s != fb_s]
    outro_conc = ok[(fa_s == outro) & (fb_s == outro)]
    sel = set(div) | set(outro_conc)
    ids = [i for i in ok if i in sel]              # mantém a ordem da planilha
    obs = lambda d: d.loc[ids, "observacoes"] if "observacoes" in d else ""
    out = pd.DataFrame({
        "tipo": ["divergencia" if i in set(div) else "outro_concordante" for i in ids],
        "justificativa": a.loc[ids, "justificativa"],
        "fator_A": a.loc[ids, "fator_principal"], "trecho_A": a.loc[ids, "trecho_evidencia"],
        "fator_B": b.loc[ids, "fator_principal"], "trecho_B": b.loc[ids, "trecho_evidencia"],
        "duvida_A": a.loc[ids, DUVIDA] if DUVIDA in a else "",
        "duvida_B": b.loc[ids, DUVIDA] if DUVIDA in b else "",
        "obs_A": obs(a), "obs_B": obs(b),
        "fator_consenso": ["" if i in set(div) else outro for i in ids],
        "motivo_outro": "",      # se o consenso for Outro: analogia, adesao ou sem_fator
        "regra_usada": "",       # regra do codebook que resolveu (1-5, fronteira, terceiro)
    }, index=pd.Index(ids, name="id_unidade"))
    _csv(out, SAIDA / "consenso.csv")
    print(f"\nPara a reunião de consenso: {SAIDA / 'consenso.csv'} "
          f"({len(div)} divergências + {len(outro_conc)} casos Outro concordantes)")


# ------------------------------------------------------------------------------
# Modo 3: revisar a máscara sem expor GT, consenso ou ΔSP
# ------------------------------------------------------------------------------

# Só o que costuma indicar vazamento: valores da escala soltos no texto e autoidentificação.
# "backend", "frontend" e "UI" ficam de fora: são conteúdo técnico e aparecem em quase tudo.
_SUSPEITOS = re.compile(
    r"(?<![\w.,])(?:1|2|3|5|8|13|21|34|55)(?![\w.,]\d)\b|"
    r"\b(?:s[êe]nior|desenvolvedor\w*|analista|tester|testador\w*|meu\s+papel|minha\s+fun[çc][ãa]o|"
    r"minha\s+perspectiva|sou\s+(?:o|a|um|uma)\b|\bQA\b)", re.I)


def revisar_mascara(contexto: int = 45) -> None:
    """
    Mostra só os trechos SUSPEITOS do texto mascarado (números e palavras de papel), com um
    pouco de contexto. Não lê nem mostra ground truth, consenso, ΔSP ou papel do agente.
    Números de conteúdo ("3 telas") e menções técnicas ("a API do backend") são esperados.
    """
    caminho = SAIDA / "chave_mestra.csv"
    if not caminho.exists():
        raise SystemExit(f"{caminho} não existe: rode primeiro o modo de preparar.")
    d = pd.read_csv(caminho, usecols=["id_unidade", "justificativa_mascarada"], dtype=str).fillna("")
    total = 0
    for uid, txt in zip(d["id_unidade"], d["justificativa_mascarada"]):
        trechos = []
        for m in _SUSPEITOS.finditer(txt):
            ini, fim = max(0, m.start() - contexto), min(len(txt), m.end() + contexto)
            trechos.append(("…" if ini else "") + txt[ini:m.start()] + ">>" + m.group() + "<<"
                           + txt[m.end():fim] + ("…" if fim < len(txt) else ""))
        if trechos:
            total += 1
            print(f"\n[{uid}]")
            for t in trechos:
                print("   " + " ".join(t.split()))
    print(f"\n{total} de {len(d)} justificativas com trechos para conferir. "
          "Vazamento real (papel autodeclarado ou valor votado): edite a célula nas DUAS "
          "planilhas de avaliador, ou ajuste a máscara e gere de novo.")


# ------------------------------------------------------------------------------
# Modo 4: consolidar (depois da reunião de consenso)
# ------------------------------------------------------------------------------

MOTIVOS_OUTRO = {"analogia", "adesao", "adesão", "sem_fator", "sem fator", "sem-fator"}


def consolidar(arq_a: str, arq_b: str, arq_consenso: str) -> None:
    """
    Junta concordâncias + decisões de consenso num fator final por justificativa,
    cruza com a chave mestra (grupo, rodada, papel, ΔSP) e gera results/h6/h6_final.csv.
    """
    a, b = _ler(arq_a), _ler(arq_b)
    c = pd.read_csv(arq_consenso, dtype=str, encoding="utf-8-sig").fillna("")
    c = c.apply(lambda col: col.str.strip()).set_index("id_unidade")

    pend = c[c["fator_consenso"] == ""]
    if len(pend):
        raise SystemExit(f"[ERRO] {len(pend)} linha(s) sem fator_consenso: {list(pend.index)}")
    invalidos = c[~c["fator_consenso"].isin(CATEGORIAS)]
    if len(invalidos):
        raise SystemExit(f"[ERRO] fator_consenso fora das categorias: {invalidos['fator_consenso'].to_dict()}")
    outro = CATEGORIAS[-1]
    sem_motivo = c[(c["fator_consenso"] == outro) & (c["motivo_outro"] == "")]
    if len(sem_motivo):
        print(f"[AVISO] {len(sem_motivo)} caso(s) Outro sem motivo_outro: {list(sem_motivo.index)}")

    comuns = a.index.intersection(b.index)
    final = pd.DataFrame(index=comuns)
    final["fator_A"], final["fator_B"] = a.loc[comuns, "fator_principal"], b.loc[comuns, "fator_principal"]
    final["fator_final"] = np.where(final["fator_A"] == final["fator_B"], final["fator_A"], "")
    final["origem"] = np.where(final["fator_final"] != "", "concordancia", "")
    em_c = final.index.intersection(c.index)
    final.loc[em_c, "fator_final"] = c.loc[em_c, "fator_consenso"]
    final.loc[em_c, "origem"] = np.where(c.loc[em_c, "tipo"] == "divergencia", "consenso", "concordancia")
    final["motivo_outro"] = ""
    final.loc[em_c, "motivo_outro"] = c.loc[em_c, "motivo_outro"]
    final["regra_usada"] = ""
    if "regra_usada" in c:
        final.loc[em_c, "regra_usada"] = c.loc[em_c, "regra_usada"]

    # Secundário final = marcado pelos DOIS avaliadores (critério conservador) e diferente do principal
    for col, nome in SECUNDARIAS.items():
        if col in a and col in b:
            ambos = a.loc[comuns, col].str.lower().isin(_PRESENTE) & b.loc[comuns, col].str.lower().isin(_PRESENTE)
            final[col] = (ambos & (final["fator_final"] != nome)).astype(int)

    faltando = final[final["fator_final"] == ""]
    if len(faltando):
        raise SystemExit(f"[ERRO] Divergências que não estão no arquivo de consenso: {list(faltando.index)}")

    chave_p = SAIDA / "chave_mestra.csv"
    if chave_p.exists():
        chave = pd.read_csv(chave_p, dtype=str, encoding="utf-8-sig").set_index("id_unidade")
        cols = [k for k in ("issue_id", "grupo", "rodada", "papel", "story_points", "delta_sp",
                            "direcao_delta_sp", "delta_sp_total_agente") if k in chave]
        final = final.join(chave[cols])
    final.index.name = "id_unidade"
    _csv(final, SAIDA / "h6_final.csv")

    n = len(final)
    print(f"\nFator final ({n} justificativas; {int((final['origem'] == 'consenso').sum())} decididas em consenso):")
    print(final["fator_final"].value_counts().to_frame("n").assign(pct=lambda d: (d["n"] / n * 100).round(1)))
    with pd.option_context("display.width", 200, "display.max_columns", None):
        for por in ("grupo", "papel", "rodada"):
            if por in final:
                print(f"\nPor {por} (% da linha):")
                print((pd.crosstab(final[por], final["fator_final"], normalize="index") * 100).round(1))
    if SECUNDARIAS and all(c in final for c in SECUNDARIAS):
        print("\nFatores secundários (marcados pelos dois avaliadores):")
        print(final[list(SECUNDARIAS)].sum().rename(SECUNDARIAS).to_string())
    mo = final.loc[final["fator_final"] == outro, "motivo_outro"]
    if len(mo):
        print("\nMotivos dos casos Outro:")
        print(mo.replace("", "(sem motivo)").value_counts().to_string())
    print(f"\nArquivo final: {SAIDA / 'h6_final.csv'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Materiais e Kappa da H6.")
    ap.add_argument("--padrao", default="results/raw/*.jsonl")
    ap.add_argument("--projeto", default="SIS-ASTROS")
    ap.add_argument("--modelo", default=None)
    ap.add_argument("--contexto", default=None, choices=["rag", "few_shot"])
    ap.add_argument("--revisar-mascara", action="store_true",
                    help="Lista só os trechos suspeitos do texto mascarado, sem GT nem consenso")
    ap.add_argument("--consolidar", nargs=3, metavar=("AVALIADOR_A.xlsx", "AVALIADOR_B.xlsx", "CONSENSO.csv"),
                    help="Depois da reunião: gera o fator final por justificativa (h6_final.csv)")
    ap.add_argument("--kappa", nargs=2, metavar=("AVALIADOR_A.xlsx", "AVALIADOR_B.xlsx"))
    args = ap.parse_args()
    if args.consolidar:
        consolidar(*args.consolidar)
    elif args.revisar_mascara:
        revisar_mascara()
    elif args.kappa:
        calcular_kappa(*args.kappa)
    else:
        preparar(args)