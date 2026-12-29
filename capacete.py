"""Monitor de capacete: toda a lógica, sem interface.

Fluxo: vídeo -> YOLO + rastreamento -> 3 recortes por pessoa -> Haiku descreve e
classifica cada recorte -> o CÓDIGO decide por pessoa e calcula os indicadores.

"Pessoa" aqui é uma passagem pela câmera: quem sai e volta conta de novo.
Uso: python capacete.py videos/arquivo.mp4 [--exemplo]
"""
import base64
import csv
import json
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import anthropic
import cv2
import numpy as np
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont

BASE = Path(__file__).resolve().parent
PASTA_VIDEOS = BASE / "videos"
PASTA_EVIDENCIAS = BASE / "evidencias"
PASTA_EXEMPLO = BASE / "exemplo"
ARQ_ZONAS = BASE / "zonas.json"

MODELO_IA = "claude-haiku-5-5"
PRECO_ENTRADA, PRECO_SAIDA = 0.10, 0.50  # US$ por milhão de tokens; mude junto com o modelo
MODELO_YOLO = BASE / "yolo11n.pt"

AVISO = "Apoio à prevenção. Não substitui a equipe de segurança."
CREDITO = "Vídeos de exemplo: Intel, sample-videos (CC BY 4.0), com anotações e desfoque."

QUADROS_POR_SEGUNDO = 10   # quadros analisados por segundo de vídeo
SEGUNDOS_MINIMOS = 1.0
CONFIANCA_MINIMA = 0.5     # a pessoa precisa atingir isso em pelo menos um quadro
MAX_PESSOAS = 25
RECORTES = 3
AMOSTRA_PEQUENA = 10
MAX_QUADROS = 16           # quadros anotados guardados para exibição

COM, SEM, NAO_VE, VERIFICAR = "com capacete", "sem capacete", "não dá para ver", "verificar"
CORES = {COM: (22, 163, 74), SEM: (220, 38, 38), VERIFICAR: (130, 130, 130)}  # RGB

ZONAS_PADRAO = [
    {"nome": "Lado esquerdo", "x1": 0, "y1": 0, "x2": 50, "y2": 100},
    {"nome": "Lado direito", "x1": 50, "y1": 0, "x2": 100, "y2": 100},
]


class ErroCapacete(Exception):
    """Erro com mensagem pronta para mostrar a quem usa."""


# ---------------------------------------------------------------- 1 e 2: vídeo e rastreamento

def carregar_yolo():
    from ultralytics import YOLO, settings
    settings.update({"sync": False})  # sem telemetria
    try:
        return YOLO(str(MODELO_YOLO))
    except Exception as e:
        raise ErroCapacete(f"Não foi possível carregar ou baixar o YOLO ({MODELO_YOLO.name}). "
                           f"A rede pode estar bloqueando. Detalhe: {e}") from e


def regiao_cabeca(caixa, margem=0.0):
    """Topo da caixa da pessoa. Se só a cabeça aparece, a região é a caixa quase toda."""
    x1, y1, x2, y2 = caixa
    w, h = x2 - x1, y2 - y1
    alt = min(h, max(0.30 * h, 0.8 * w))
    return x1 - margem * w, y1 - margem * w, x2 + margem * w, y1 + alt + margem * w


def cortar(img, regiao):
    alt, larg = img.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in regiao)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(larg, x2), min(alt, y2)
    return img[y1:y2, x1:x2], (x1, y1, x2, y2)


def nitidez(img):
    cinza = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (128, 128))
    return float(cv2.Laplacian(cinza, cv2.CV_64F).var())


def cobertura(a, b):
    """Fração da região a coberta por b."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    area = (a[2] - a[0]) * (a[3] - a[1])
    return max(0, w) * max(0, h) / area if area > 0 else 0


def rastrear(video, progresso=lambda f, t: None, inicio=0, duracao=None):
    """Lê o vídeo (ou só um trecho, em segundos) uma vez. Devolve info e pessoas com seus melhores recortes."""
    modelo = carregar_yolo()
    cap = cv2.VideoCapture(str(video))
    fps, total = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or fps <= 0:
        raise ErroCapacete(f"Não consegui abrir o vídeo {Path(video).name}.")
    passo = max(1, round(fps / QUADROS_POR_SEGUNDO))
    dt = passo / fps
    primeiro = int(inicio * fps)
    fim = primeiro + int(duracao * fps) if duracao else max(total, primeiro + 1)
    trilhas, larg, alt, n, lidos = {}, 0, 0, -1, 0
    while (n + 1 < fim or not duracao) and cap.grab():
        n += 1
        if n < primeiro:
            continue
        lidos += 1
        if (n - primeiro) % passo:
            continue
        ok, img = cap.retrieve()
        if not ok:
            continue
        alt, larg = img.shape[:2]
        r = modelo.track(img, persist=True, classes=[0], tracker="bytetrack.yaml", verbose=False)[0]
        progresso(min(1, (n - primeiro) / max(min(fim, total) - primeiro, 1)), "Detectando e seguindo pessoas")
        if r.boxes.id is None:
            continue
        caixas = r.boxes.xyxy.cpu().numpy().tolist()
        for num, conf, cx in zip(r.boxes.id.int().tolist(), r.boxes.conf.tolist(), caixas):
            p = trilhas.setdefault(num, {"n": [], "t": [], "caixas": [], "conf": 0, "melhores": {}})
            p["n"].append(n)
            p["t"].append(n / fps)
            p["caixas"].append(cx)
            p["conf"] = max(p["conf"], conf)
            cabeca = regiao_cabeca(cx)
            rec, _ = cortar(img, regiao_cabeca(cx, 0.15))
            if min(rec.shape[:2]) < 24:
                continue
            # Cabeça encostada na borda de cima ou coberta por outra pessoa: só como reserva
            livre = cx[1] > 0.005 * alt and all(
                cobertura(cabeca, o) < 0.3 for o in caixas if o is not cx)
            nota = (livre, nitidez(rec))
            fatia = int(n / fps / 0.5)  # guarda o melhor a cada meio segundo
            if fatia not in p["melhores"] or nota > p["melhores"][fatia][0]:
                p["melhores"][fatia] = (nota, n / fps, rec.copy())
    cap.release()
    if not lidos:
        raise ErroCapacete("Não há quadros legíveis nesse trecho. Confira o segundo inicial.")
    pessoas = [p for p in trilhas.values()
               if len(p["t"]) * dt >= SEGUNDOS_MINIMOS and p["conf"] >= CONFIANCA_MINIMA]
    pessoas.sort(key=lambda p: p["t"][0])
    info = {"nome": Path(video).name, "fps": fps, "dt": dt, "largura": larg, "altura": alt,
            "duracao": lidos / fps}
    return info, pessoas


# ---------------------------------------------------------------- 3: escolha dos recortes

def escolher_recortes(pessoa):
    """Divide a passagem em 3 partes e pega o recorte mais nítido de cada uma."""
    cand = sorted(pessoa["melhores"].values(), key=lambda c: c[1])
    livres = [c for c in cand if c[0][0]]
    if len(livres) >= RECORTES:
        cand = livres
    if len(cand) <= RECORTES:
        return [c[2] for c in cand]
    ini, fim = cand[0][1], cand[-1][1]
    escolhidos = []
    for k in range(RECORTES):
        a, b = ini + (fim - ini) * k / RECORTES, ini + (fim - ini) * (k + 1) / RECORTES
        parte = [c for c in cand if a <= c[1] <= b and not any(c is e for e in escolhidos)]
        if parte:
            escolhidos.append(max(parte, key=lambda c: c[0]))
    resto = sorted((c for c in cand if not any(c is e for e in escolhidos)),
                   key=lambda c: c[0], reverse=True)
    escolhidos += resto[:RECORTES - len(escolhidos)]
    return [c[2] for c in escolhidos]


# ---------------------------------------------------------------- 4: classificação pela IA

FERRAMENTA_RECORTE = {
    "name": "registrar_cabeca",
    "description": "Registra o que há na cabeça visível no recorte.",
    "strict": True,
    "input_schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {  # a ordem importa: descrever antes de classificar
            "o_que_ve_na_cabeca": {"type": "string", "description":
                                   "Até 15 palavras, só sobre o que cobre a cabeça: forma, material, aba, cor."},
            "cabeca_visivel": {"type": "boolean", "description":
                               "Verdadeiro se o topo da cabeça aparece o bastante para decidir."},
            "classe": {"type": "string", "enum": [COM, SEM, NAO_VE]},
        },
        "required": ["o_que_ve_na_cabeca", "cabeca_visivel", "classe"],
    },
}

INSTRUCAO_RECORTE = (
    "Você verifica o uso de capacete de segurança em recortes de vídeo de um local de trabalho. "
    "Capacete de segurança é um casco rígido. Boné, gorro, capuz, chapéu e cabelo NÃO são capacete: "
    "nesses casos a classe é 'sem capacete'. Se o topo da cabeça estiver cortado, coberto ou borrado "
    "demais para decidir, use 'não dá para ver'. Avalie a pessoa principal do recorte. "
    "Fale só do que cobre a cabeça: não descreva nem identifique a pessoa "
    "(nada sobre rosto, idade, gênero, etnia, corpo ou identidade)."
)


def criar_cliente(chave=None):
    """Usa a chave recebida (st.secrets no app) ou, sem ela, a do .env local."""
    if not chave:
        load_dotenv(BASE / ".env", override=True)
        chave = os.getenv("ANTHROPIC_API_KEY")
    if not chave:
        raise ErroCapacete("Falta a ANTHROPIC_API_KEY (st.secrets na nuvem, .env no computador).")
    return anthropic.Anthropic(api_key=chave, timeout=60, max_retries=3)


def chamar_ferramenta(cliente, ferramenta, instrucao, conteudo, max_tokens):
    """Uma chamada com ferramenta obrigatória. Devolve (dados ou None, uso)."""
    try:
        r = cliente.messages.create(
            model=MODELO_IA, max_tokens=max_tokens, system=instrucao,
            output_config={"effort": "low"},
            tools=[ferramenta], tool_choice={"type": "tool", "name": ferramenta["name"]},
            messages=[{"role": "user", "content": conteudo}])
    except anthropic.AuthenticationError as e:
        raise ErroCapacete("A chave da API foi recusada.") from e
    except anthropic.RateLimitError as e:
        raise ErroCapacete("Limite de uso da API atingido. Tente de novo em instantes.") from e
    except anthropic.APIStatusError as e:
        raise ErroCapacete(f"A API respondeu com erro {e.status_code}: {e.message}") from e
    except anthropic.APIConnectionError as e:
        raise ErroCapacete("Sem conexão com a API da Anthropic.") from e
    uso = (r.usage.input_tokens, r.usage.output_tokens)
    if r.stop_reason != "tool_use":  # recusa, corte ou formato inválido
        return None, uso
    return next((b.input for b in r.content if b.type == "tool_use"), None), uso


def classificar_recorte(cliente, img):
    escala = 384 / max(img.shape[:2])
    img = cv2.resize(img, None, fx=escala, fy=escala,
                     interpolation=cv2.INTER_CUBIC if escala > 1 else cv2.INTER_AREA)
    dados64 = base64.standard_b64encode(cv2.imencode(".jpg", img)[1].tobytes()).decode()
    dados, uso = chamar_ferramenta(cliente, FERRAMENTA_RECORTE, INSTRUCAO_RECORTE, [
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": dados64}},
        {"type": "text", "text": "Registre o que há na cabeça."}], 1024)
    if not dados:
        return None, uso
    return (dados["classe"] if dados["cabeca_visivel"] else NAO_VE), uso


# ---------------------------------------------------------------- 5 e 6: decisão e indicadores

def decidir(votos):
    """2 votos iguais em 3 definem; o resto fica para uma pessoa verificar."""
    for classe, n in Counter(votos).most_common(1):
        if n >= 2 and classe in (COM, SEM):
            return classe
    return VERIFICAR


def contar(classes):
    c = Counter(classes)
    base = c[COM] + c[SEM]
    return {"com": c[COM], "sem": c[SEM], "verificar": c[VERIFICAR],
            "adesao": c[COM] / base if base else None}


def calcular_indicadores(info, pessoas):
    ind = contar(p["classe"] for p in pessoas if p["classe"])
    por_quadro = Counter(n for p in pessoas for n in p["n"])
    ind["maximo_simultaneo"] = max(por_quadro.values(), default=0)
    momentos = []
    for t in sorted({t for p in pessoas if p["classe"] == SEM for t in p["t"]}):
        if momentos and t - momentos[-1][1] <= 1.0:
            momentos[-1][1] = t
        else:
            momentos.append([t, t])
    ind["momentos_sem"] = [[round(a, 1), round(b + info["dt"], 1)] for a, b in momentos]
    return ind


# ---------------------------------------------------------------- 7: zonas (em % da imagem)

def carregar_zonas(nome_video):
    if ARQ_ZONAS.exists():
        return json.loads(ARQ_ZONAS.read_text("utf-8")).get(nome_video, ZONAS_PADRAO)
    return ZONAS_PADRAO


def salvar_zonas(nome_video, zonas):
    todas = json.loads(ARQ_ZONAS.read_text("utf-8")) if ARQ_ZONAS.exists() else {}
    todas[nome_video] = zonas
    ARQ_ZONAS.write_text(json.dumps(todas, ensure_ascii=False, indent=2), "utf-8")


def validar_zonas(linhas):
    zonas, nomes = [], set()
    for z in linhas:
        nome = str(z.get("nome") or "").strip()
        try:
            x1, y1, x2, y2 = (float(z[k]) for k in ("x1", "y1", "x2", "y2"))
        except (TypeError, ValueError, KeyError):
            raise ErroCapacete("Preencha nome e as quatro medidas de cada zona.") from None
        if not nome or nome in nomes:
            raise ErroCapacete("Cada zona precisa de um nome próprio.")
        if not (0 <= x1 < x2 <= 100 and 0 <= y1 < y2 <= 100):
            raise ErroCapacete(f"Zona '{nome}': use valores de 0 a 100, com x1 < x2 e y1 < y2.")
        nomes.add(nome)
        zonas.append({"nome": nome, "x1": x1, "y1": y1, "x2": x2, "y2": y2})
    return zonas


def adesao_por_zona(info, pessoas, zonas):
    """A pessoa conta na zona em que seus pés ficaram por pelo menos 1 segundo."""
    saida = []
    for z in zonas:
        classes = []
        for p in pessoas:
            if not p["classe"]:
                continue
            dentro = sum(z["x1"] <= 50 * (c[0] + c[2]) / info["largura"] <= z["x2"]
                         and z["y1"] <= 100 * c[3] / info["altura"] <= z["y2"] for c in p["caixas"])
            if dentro * info["dt"] >= SEGUNDOS_MINIMOS:
                classes.append(p["classe"])
        saida.append({"zona": z["nome"], **contar(classes)})
    return saida


# ---------------------------------------------------------------- 8: diagnóstico coletivo

FERRAMENTA_DIAGNOSTICO = {
    "name": "sugerir_acoes",
    "description": "Registra a leitura dos números e ações coletivas de prevenção.",
    "strict": True,
    "input_schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "leitura": {"type": "string", "description": "1 ou 2 frases sobre o que os números mostram."},
            "acoes": {"type": "array", "description": "De 1 a 3 ações, da mais à menos importante.", "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "tipo": {"type": "string", "enum": ["sinalização", "conversa de segurança", "controle de acesso"]},
                    "onde": {"type": "string", "description": "Nome da zona ou 'todo o local'."},
                    "acao": {"type": "string", "description": "Uma frase, concreta e coletiva."},
                },
                "required": ["tipo", "onde", "acao"],
            }},
        },
        "required": ["leitura", "acoes"],
    },
}

INSTRUCAO_DIAGNOSTICO = (
    "Você apoia a prevenção de acidentes. Recebe só números agregados do uso de capacete em um vídeo "
    "e sugere, em português do Brasil, ações COLETIVAS: sinalização, conversa de segurança ou controle "
    "de acesso. Nunca sugira punição, advertência a trabalhador, identificação ou acompanhamento "
    "individual. Use apenas os números recebidos, sem inventar causas. 'verificar' são casos que o "
    "sistema não decidiu e não entram na adesão. A mesma pessoa conta em toda zona por onde passou: "
    "nunca some zonas nem diga que todos os casos ficam em uma delas. Não compare zonas com poucas pessoas como se fosse "
    "conclusão. Se 'amostra_pequena' for verdadeiro, diga na leitura que a amostra é pequena. "
    "Se não houver ninguém sem capacete, sugira só manter a prevenção."
)
PUNICAO = re.compile(r"puni|demiss|demitir|suspens[ãa]o d|multa", re.I)


def diagnosticar(cliente, indicadores, zonas):
    total = indicadores["com"] + indicadores["sem"] + indicadores["verificar"]
    pequena = total < AMOSTRA_PEQUENA
    if total == 0:
        return {"leitura": "Nenhuma pessoa contada neste vídeo.", "acoes": [], "amostra_pequena": True}, (0, 0)
    numeros = {**indicadores, "momentos_sem": len(indicadores["momentos_sem"]),
               "pessoas": total, "amostra_pequena": pequena, "zonas": zonas}
    dados, uso = chamar_ferramenta(cliente, FERRAMENTA_DIAGNOSTICO, INSTRUCAO_DIAGNOSTICO,
                                   json.dumps(numeros, ensure_ascii=False), 2048)
    if not dados:
        dados = {"leitura": "A IA não gerou o diagnóstico desta vez.", "acoes": []}
    acoes = [a for a in dados["acoes"] if not PUNICAO.search(a["acao"])][:3]
    return {"leitura": dados["leitura"], "acoes": acoes, "amostra_pequena": pequena}, uso


def custo(usos):
    ent, sai = sum(u[0] for u in usos), sum(u[1] for u in usos)
    return {"chamadas": len(usos), "tokens_entrada": ent, "tokens_saida": sai,
            "usd": (ent * PRECO_ENTRADA + sai * PRECO_SAIDA) / 1e6}


# ---------------------------------------------------------------- 9: desfoque e anotação

def desfocar(img, regiao):
    """Reduz a cabeça a poucos blocos: a cor sobrevive, os traços do rosto não."""
    parte, (x1, y1, x2, y2) = cortar(img, regiao)
    if parte.size == 0:
        return
    blocos = cv2.resize(parte, (5, 5), interpolation=cv2.INTER_AREA)
    img[y1:y2, x1:x2] = cv2.resize(blocos, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)


def caixas_para_desfocar(modelo, img):
    """Busca extra em alta resolução e confiança bem baixa: pega quem está longe e não foi contado.

    Serve só ao desfoque; não entra em nenhuma contagem.
    """
    caixas = []
    for tamanho in (640, 1920):
        caixas += modelo.predict(img, classes=[0], conf=0.03, imgsz=tamanho, verbose=False)[0].boxes.xyxy.cpu().tolist()
    return caixas


def fonte(tam, negrito=False):
    # Arial no Windows; DejaVu no Linux da nuvem (packages.txt). A fonte padrão do Pillow não tem acentos.
    for arq in ("arialbd.ttf", "DejaVuSans-Bold.ttf") if negrito else ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(arq, tam)
        except OSError:
            continue
    return ImageFont.load_default(tam)


def etiqueta(d, x, y, texto, cor, tam):
    f = fonte(tam, True)
    x1, y1, x2, y2 = d.textbbox((x, y), texto, font=f)
    d.rectangle((x1 - 4, y1 - 3, x2 + 4, y2 + 3), fill=cor)
    d.text((x, y), texto, font=f, fill="white")


def desenhar_zonas(quadro, zonas):
    img = Image.fromarray(quadro)
    d = ImageDraw.Draw(img)
    w, h = img.size
    for z in zonas:
        d.rectangle((z["x1"] * w / 100, z["y1"] * h / 100, z["x2"] * w / 100 - 1, z["y2"] * h / 100 - 1),
                    outline=(37, 99, 235), width=max(2, w // 400))
        tam = max(13, w // 60)  # embaixo, para não cobrir o rótulo das pessoas
        etiqueta(d, z["x1"] * w / 100 + 10, z["y2"] * h / 100 - tam - 14, z["nome"], (37, 99, 235), tam)
    return np.array(img)


def escolher_quadros(info, pessoas):
    presentes, sem, cortadas, folga = Counter(), Counter(), Counter(), Counter()
    for p in pessoas:
        for n, cx in zip(p["n"], p["caixas"]):
            presentes[n] += 1
            cortadas[n] += cx[3] > 0.97 * info["altura"]  # pés fora da imagem
            folga[n] = max(folga[n], (cx[2] - cx[0]) / (cx[3] - cx[1]))  # caixa larga = mal ajustada
            sem[n] += p["classe"] == SEM
    ordem = sorted(presentes)
    if not ordem:
        return [], None
    principal = max(ordem, key=lambda n: (sem[n] > 0, presentes[n], -cortadas[n], sem[n], -folga[n]))
    passo = max(1, len(ordem) / (MAX_QUADROS - 1))
    return sorted({ordem[int(i * passo)] for i in range(min(len(ordem), MAX_QUADROS - 1))} | {principal}), principal


def gerar_quadros(video, info, pessoas):
    """Segunda leitura: desfoca todas as cabeças e só então desenha as caixas."""
    alvo, principal = escolher_quadros(info, pessoas)
    if not alvo:
        return []
    modelo = carregar_yolo()
    cap, quadros, n, alvos = cv2.VideoCapture(str(video)), [], -1, set(alvo)
    while cap.grab() and n < alvo[-1]:
        n += 1
        if n not in alvos:
            continue
        ok, img = cap.retrieve()
        if not ok:
            continue
        atuais = [(p["classe"] or VERIFICAR, p["caixas"][p["n"].index(n)]) for p in pessoas if n in p["n"]]
        soltas = caixas_para_desfocar(modelo, img)
        for cx in [c for _, c in atuais] + soltas:
            desfocar(img, regiao_cabeca(cx, 0.05))
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pil)
        for classe, cx in atuais:
            d.rectangle(cx, outline=CORES[classe], width=max(2, info["largura"] // 320))
            tam = max(13, info["largura"] // 70)
            etiqueta(d, cx[0] + 4, max(4, cx[1] - tam - 8), classe, CORES[classe], tam)
        if pil.width > 1280:
            pil = pil.resize((1280, round(pil.height * 1280 / pil.width)))
        quadros.append({"t": round(n / info["fps"], 1), "principal": n == principal, "img": np.array(pil)})
    cap.release()
    return quadros


# ---------------------------------------------------------------- análise completa

def analisar(video, nome=None, progresso=lambda f, t: None, *, inicio=0, duracao=None,
             zonas=None, gabarito=None, chave=None):
    """Análise completa. zonas e gabarito: se não vierem, são lidos dos arquivos locais."""
    relogio = time.perf_counter()
    cliente = criar_cliente(chave)
    info, pessoas = rastrear(video, lambda f, t: progresso(0.7 * f, t), inicio, duracao)
    info["nome"] = nome or info["nome"]
    avisos = []
    if len(pessoas) > MAX_PESSOAS:
        avisos.append(f"O vídeo tem {len(pessoas)} pessoas. Só as primeiras {MAX_PESSOAS} foram "
                      "classificadas e entram na adesão; as demais aparecem em cinza.")
    progresso(0.72, "Classificando recortes")
    lotes = [escolher_recortes(p) for p in pessoas[:MAX_PESSOAS]]
    with ThreadPoolExecutor(8) as ex:
        respostas = list(ex.map(lambda r: classificar_recorte(cliente, r), [r for l in lotes for r in l]))
    usos, falhas, it = [u for _, u in respostas], sum(c is None for c, _ in respostas), iter(respostas)
    for i, p in enumerate(pessoas):
        p["classe"] = decidir([next(it)[0] for _ in lotes[i]]) if i < MAX_PESSOAS else None
        del p["melhores"]  # os recortes não são guardados
    if falhas:
        avisos.append(f"{falhas} recorte(s) ficaram sem resposta válida da IA e não contaram como voto.")
    indicadores = calcular_indicadores(info, pessoas)
    zonas = zonas or carregar_zonas(info["nome"])
    por_zona = adesao_por_zona(info, pessoas, zonas)
    progresso(0.85, "Gerando diagnóstico")
    diag, uso = diagnosticar(cliente, indicadores, por_zona)
    usos += [uso] if any(uso) else []
    progresso(0.9, "Desfocando rostos e anotando quadros")
    quadros = gerar_quadros(video, info, pessoas)
    progresso(1.0, "Pronto")
    return {"info": info, "pessoas": pessoas, "indicadores": indicadores, "zonas": zonas,
            "por_zona": por_zona, "diagnostico": diag, "quadros": quadros, "avisos": avisos,
            "usos": usos, "custo": custo(usos), "tempo_s": round(time.perf_counter() - relogio, 1),
            "teste": testar(info, pessoas, gabarito)}


# ---------------------------------------------------------------- 10: teste com gabarito

POSICAO = {"esquerda": 1 / 6, "centro": 0.5, "direita": 5 / 6}


def ler_posicao(texto):
    """'esquerda', 'centro', 'direita' ou um número de 0 a 100 (% a partir da esquerda)."""
    if texto in POSICAO:
        return POSICAO[texto]
    x = float(texto.replace("%", "").replace(",", ".")) / 100
    if not 0 <= x <= 1:
        raise ValueError(texto)
    return x


def ler_gabarito(nome_video):
    """gabarito.csv é a contagem de quem usa; o rascunho só vale enquanto ela não existe."""
    for arq, provisorio in ((BASE / "gabarito.csv", False), (BASE / "gabarito_rascunho.csv", True)):
        if not arq.exists():
            continue
        texto = arq.read_text("utf-8-sig")
        linhas = []
        for i, l in enumerate(csv.DictReader(texto.splitlines(), delimiter=";" if ";" in texto else ","), 2):
            try:
                l = {k.strip(): v.strip().lower() for k, v in l.items()}
                item = {"video": l["video"], "t": float(l["segundo"].replace(",", ".")),
                        "x": ler_posicao(l["posicao"]),
                        "classe": {"com": COM, "sem": SEM}[l["classe"]], "bone": l["bone"] == "sim"}
            except (KeyError, ValueError, AttributeError, TypeError):
                raise ErroCapacete(f"{arq.name}, linha {i}: confira as colunas video, segundo, posicao "
                                   "(0 a 100, ou esquerda/centro/direita), classe (com/sem), bone (sim/nao).") from None
            if item["video"] == nome_video.lower():
                linhas.append(item)
        return linhas, provisorio
    return [], False


def ler_linhas_gabarito(linhas):
    """Gabarito digitado na interface: dicionários com segundo, posicao, classe e bone."""
    saida = []
    for i, l in enumerate(linhas, 1):
        if all(l.get(k) in (None, "") for k in ("segundo", "posicao", "classe")):
            continue
        try:
            t, x = float(l["segundo"]), float(l["posicao"]) / 100
            if t != t or not 0 <= x <= 1:
                raise ValueError
            saida.append({"t": t, "x": x, "classe": {"com": COM, "sem": SEM}[l["classe"]],
                          "bone": bool(l.get("bone"))})
        except (KeyError, TypeError, ValueError):
            raise ErroCapacete(f"Linha {i} da contagem: preencha segundo, posição (0 a 100) e classe.") from None
    return saida


def testar(info, pessoas, gabarito=None):
    """gabarito: (linhas, provisorio). Sem ele, usa os arquivos locais."""
    gab, provisorio = gabarito or ler_gabarito(info["nome"])
    if not gab:
        return None
    pessoas = [p for p in pessoas if p["classe"]]
    pares = []
    for i, g in enumerate(gab):
        for j, p in enumerate(pessoas):
            k = min(range(len(p["t"])), key=lambda k: abs(p["t"][k] - g["t"]))
            atraso = abs(p["t"][k] - g["t"])
            if atraso <= 1.5:
                x = (p["caixas"][k][0] + p["caixas"][k][2]) / 2 / info["largura"]
                pares.append((abs(x - g["x"]) + atraso / 3, i, j))
    achado, usados = {}, set()
    for _, i, j in sorted(pares):
        if i not in achado and j not in usados:
            achado[i] = pessoas[j]["classe"]
            usados.add(j)
    sem = [achado.get(i) for i, g in enumerate(gab) if g["classe"] == SEM]
    bones = [achado.get(i) for i, g in enumerate(gab) if g["bone"]]
    sobra = [p["classe"] for j, p in enumerate(pessoas) if j not in usados]
    c = contar(p["classe"] for p in pessoas)
    g_com = sum(g["classe"] == COM for g in gab)
    return {
        "provisorio": provisorio,
        "contagem": [
            {"item": "Pessoas", "gabarito": len(gab), "sistema": len(pessoas)},
            {"item": "Com capacete", "gabarito": g_com, "sistema": c["com"]},
            {"item": "Sem capacete", "gabarito": len(gab) - g_com, "sistema": c["sem"]},
            {"item": "Verificar", "gabarito": 0, "sistema": c["verificar"]},
        ],
        "sem_total": len(sem),
        "sem_dito_com": sem.count(COM),
        "sem_verificar": sem.count(VERIFICAR),
        "sem_nao_encontrado": sem.count(None),
        "alarmes_falsos": sum(g["classe"] == COM and achado.get(i) == SEM for i, g in enumerate(gab)) + sobra.count(SEM),
        "bone_total": len(bones),
        "bone_erros": bones.count(COM),
        "contadas_a_mais": len(sobra),
    }


def linhas_teste(t):
    """Tabela do teste em texto, usada no app e na evidência."""
    linhas = [(f"{c['item']} (gabarito / sistema / erro)",
               f"{c['gabarito']} / {c['sistema']} / {c['sistema'] - c['gabarito'] or 0:+d}".replace("+0", "0")) for c in t["contagem"]]
    perdidos = t["sem_dito_com"] + t["sem_verificar"] + t["sem_nao_encontrado"]
    linhas.append(("Sem capacete e não detectados", (
        f"{perdidos} de {t['sem_total']} ({t['sem_dito_com']} dito 'com', {t['sem_verificar']} 'verificar', "
        f"{t['sem_nao_encontrado']} não encontrado)") if t["sem_total"] else "não medido: ninguém sem capacete"))
    linhas.append(("Alarmes falsos", str(t["alarmes_falsos"])))
    linhas.append(("Erros com boné", f"{t['bone_erros']} de {t['bone_total']}" if t["bone_total"]
                   else "não medido: ninguém de boné"))
    linhas.append(("Pessoas contadas a mais", str(t["contadas_a_mais"])))
    return linhas


# ---------------------------------------------------------------- 11 e 12: exemplo e evidência

def pct(v):
    return "sem dados" if v is None else f"{100 * v:.0f}%"


def salvar_exemplo(r):
    """Guarda só dados agregados e quadros já desfocados: nada por pessoa."""
    pasta = PASTA_EXEMPLO / Path(r["info"]["nome"]).stem
    pasta.mkdir(parents=True, exist_ok=True)
    for antigo in pasta.glob("quadro_*.jpg"):
        antigo.unlink()
    dados = {k: r[k] for k in ("info", "indicadores", "zonas", "por_zona", "diagnostico", "avisos",
                               "custo", "tempo_s", "teste")}
    dados["quadros"] = []
    for i, q in enumerate(r["quadros"]):
        Image.fromarray(q["img"]).save(pasta / f"quadro_{i:02d}.jpg", quality=85)
        dados["quadros"].append({"t": q["t"], "principal": q["principal"]})
    (pasta / "resultado.json").write_text(json.dumps(dados, ensure_ascii=False, indent=2), "utf-8")
    return pasta


def listar_exemplos():
    return sorted(p.parent.name for p in PASTA_EXEMPLO.glob("*/resultado.json"))


def carregar_exemplo(nome):
    pasta = PASTA_EXEMPLO / nome
    r = json.loads((pasta / "resultado.json").read_text("utf-8"))
    for i, q in enumerate(r["quadros"]):
        q["img"] = np.array(Image.open(pasta / f"quadro_{i:02d}.jpg").convert("RGB"))
    return r


def quebrar(d, texto, f, largura):
    linhas, atual = [], ""
    for palavra in texto.split():
        teste = f"{atual} {palavra}".strip()
        if atual and d.textlength(teste, font=f) > largura:
            linhas.append(atual)
            atual = palavra
        else:
            atual = teste
    return linhas + [atual]


def montar_evidencia(r):
    """Devolve (imagem, nome do arquivo com data e hora)."""
    agora, ind, L, m = datetime.now(), r["indicadores"], 1280, 40
    tela = Image.new("RGB", (L, 2400), "white")
    d = ImageDraw.Draw(tela)
    preto, cinza = (25, 25, 25), (95, 95, 95)
    d.text((m, 28), "Monitor de capacete", font=fonte(34, True), fill=preto)
    d.text((m, 72), f"{r['info']['nome']}  |  gerado em {agora:%d/%m/%Y %H:%M}", font=fonte(18), fill=cinza)
    d.text((m, 98), AVISO, font=fonte(20, True), fill=(180, 83, 9))
    y = 140
    quadro = next((q for q in r["quadros"] if q["principal"]), None)
    if quadro:
        img = Image.fromarray(desenhar_zonas(quadro["img"], r["zonas"]))
        img = img.resize((L - 2 * m, round(img.height * (L - 2 * m) / img.width)))
        tela.paste(img, (m, y))
        y += img.height + 24
    cartoes = [("Com capacete", ind["com"]), ("Sem capacete", ind["sem"]), ("Verificar", ind["verificar"]),
               ("Adesão", pct(ind["adesao"])), ("Máx. ao mesmo tempo", ind["maximo_simultaneo"]),
               ("Momentos sem", len(ind["momentos_sem"]))]
    lc = (L - 2 * m) / len(cartoes)
    for i, (rot, val) in enumerate(cartoes):
        d.text((m + i * lc, y), str(val), font=fonte(34, True), fill=preto)
        d.text((m + i * lc, y + 42), rot, font=fonte(17), fill=cinza)
    y += 84

    def tabela(titulo, linhas):
        nonlocal y
        d.text((m, y), titulo, font=fonte(21, True), fill=preto)
        y += 34
        for a, b in linhas:
            d.line((m, y - 4, L - m, y - 4), fill=(225, 225, 225))
            d.text((m, y), a, font=fonte(18), fill=preto)
            for parte in quebrar(d, b, fonte(18), L - m - 520):
                d.text((520, y), parte, font=fonte(18), fill=preto)
                y += 25
            y += 4
        y += 16

    tabela("Adesão por zona (com / sem / verificar)",
           [(z["zona"], f"{pct(z['adesao'])}  ({z['com']} / {z['sem']} / {z['verificar']})") for z in r["por_zona"]])
    t = r["teste"]
    if t:
        tabela("Teste com gabarito" + (" PROVISÓRIO (rascunho do Claude, não conferido)" if t["provisorio"] else ""),
               linhas_teste(t))
    else:
        tabela("Teste com gabarito", [("Situação", "não medido: não há gabarito para este vídeo")])
    rodape = [f"Custo: US$ {r['custo']['usd']:.4f} ({r['custo']['chamadas']} chamadas, {MODELO_IA})  |  "
              f"Tempo: {r['tempo_s']:.0f} s para {r['info']['duracao']:.0f} s de vídeo"]
    if r["diagnostico"]["amostra_pequena"]:
        rodape.append(f"Amostra pequena (menos de {AMOSTRA_PEQUENA} pessoas): não generalize os números.")
    rodape += r["avisos"]
    if Path(r["info"]["nome"]).stem in listar_exemplos():
        rodape.append(CREDITO)
    for linha in rodape:
        for parte in quebrar(d, linha, fonte(16), L - 2 * m):
            d.text((m, y), parte, font=fonte(16), fill=cinza)
            y += 23
    return tela.crop((0, 0, L, y + 24)), f"evidencia_{Path(r['info']['nome']).stem}_{agora:%Y-%m-%d_%H-%M-%S}.png"


def gerar_evidencia(r):
    PASTA_EVIDENCIAS.mkdir(exist_ok=True)
    img, nome = montar_evidencia(r)
    img.save(PASTA_EVIDENCIAS / nome)
    return PASTA_EVIDENCIAS / nome


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        res = analisar(sys.argv[1])
    except ErroCapacete as erro:
        sys.exit(str(erro))
    if "--exemplo" in sys.argv:
        print("Exemplo:", salvar_exemplo(res))
    print("Evidência:", gerar_evidencia(res))
    print(json.dumps({k: res[k] for k in ("indicadores", "por_zona", "diagnostico", "custo", "tempo_s",
                                          "avisos", "teste")}, ensure_ascii=False, indent=2))
