"""App público. Toda a análise vem de capacete.py. Local: streamlit run streamlit_app.py"""
import io
import tempfile
import threading
import urllib.request
from datetime import date
from pathlib import Path

import streamlit as st

import capacete as c

# Limites da versão pública: a chave é de quem publicou
MAX_SEGUNDOS = 20
MAX_MB = 100
ANALISES_POR_SESSAO = 5
ANALISES_POR_DIA = 40

URL_INTEL = "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/"
EXEMPLOS = {  # vídeos encenados da Intel, baixados na hora: nenhum vídeo fica no repositório
    "Galpão, com capacete": {"arquivo": "worker-zone-detection.mp4", "inicio": 33, "duracao": 11},
    "Sala, sem capacete": {"arquivo": "one-by-one-person-detection.mp4", "inicio": 14, "duracao": 16},
}

st.set_page_config(page_title="Monitor de capacete", layout="wide")
estado = st.session_state


@st.cache_resource
def controle():
    """Compartilhado entre visitantes: só contagem de uso, nada sobre vídeos."""
    return {"dia": None, "usos": 0, "conta": threading.Lock(), "vez": threading.Lock()}


@st.cache_data(show_spinner="Baixando o vídeo de exemplo", max_entries=2)
def baixar_exemplo(arquivo):
    with urllib.request.urlopen(URL_INTEL + arquivo, timeout=60) as resposta:
        return resposta.read(20_000_000)


def chave_api():
    try:
        return st.secrets["ANTHROPIC_API_KEY"]
    except (KeyError, FileNotFoundError):
        return None  # capacete.py tenta o .env local


def mmss(s):
    return f"{int(s) // 60}:{int(s) % 60:02d}"


def reservar_uso():
    """Conta a análise antes de rodar; devolve o motivo se algum limite foi atingido."""
    if estado.get("usos", 0) >= ANALISES_POR_SESSAO:
        return f"Limite de {ANALISES_POR_SESSAO} análises por sessão atingido. Você ainda pode ver os resultados salvos."
    ctl = controle()
    with ctl["conta"]:
        if ctl["dia"] != date.today():
            ctl["dia"], ctl["usos"] = date.today(), 0
        if ctl["usos"] >= ANALISES_POR_DIA:
            return "O limite diário deste app de demonstração foi atingido. Veja os resultados salvos ou volte amanhã."
        ctl["usos"] += 1
    estado.usos = estado.get("usos", 0) + 1
    return None


def rodar(dados, nome, inicio, duracao, zonas):
    ctl = controle()
    if not ctl["vez"].acquire(blocking=False):
        st.warning("Outra pessoa está analisando um vídeo agora. Tente de novo em um minuto.")
        return
    barra = st.progress(0.0, "Preparando")
    try:
        motivo = reservar_uso()
        if motivo:
            st.warning(motivo)
            return
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as pasta:  # apagada ao terminar
            caminho = Path(pasta) / f"video{Path(nome).suffix}"
            caminho.write_bytes(dados)
            estado.r = c.analisar(caminho, nome, lambda f, t: barra.progress(min(f, 1.0), t),
                                  inicio=inicio, duracao=duracao, zonas=zonas,
                                  gabarito=([], False), chave=chave_api())
        estado.origem, estado.rodada = "analise", estado.get("rodada", 0) + 1
    except c.ErroCapacete as e:
        st.error(str(e))
    except Exception:  # não expõe detalhes internos a visitantes; o erro completo fica no log
        import logging
        logging.exception("Falha na análise")
        st.error("A análise falhou. Tente um trecho menor ou outro vídeo.")
    finally:
        barra.empty()
        ctl["vez"].release()


st.title("Monitor de capacete")
st.write("Envie um vídeo de obra ou planta industrial. O app conta quem está com e sem capacete "
         "e sugere onde reforçar a prevenção.")
st.warning(c.AVISO)

with st.expander("Como funciona"):
    st.markdown(f"""
1. **Encontrar pessoas:** o YOLO nano, um modelo pronto, localiza e segue cada pessoa. Quem aparece por menos de 1 segundo é ignorado.
2. **Olhar a cabeça:** a IA ({c.MODELO_IA}) avalia até 3 recortes nítidos por pessoa: com capacete, sem capacete ou não dá para ver. Boné, gorro e capuz não são capacete.
3. **Decidir:** o código exige 2 respostas iguais em 3. Sem isso, a pessoa fica em "verificar".
4. **Sugerir:** a IA recebe só os números e propõe ações coletivas, nunca punição individual.

**Limites**
- Pessoas distantes ou encobertas podem não ser contadas. No nosso teste em uma obra, o sistema achou 6 de 8 pessoas.
- Quem sai e volta conta de novo.
- O teste usou 4 vídeos curtos, com contagem ainda não conferida por outra pessoa. Não use para decisões reais de segurança.
- Aqui, cada análise cobre até {MAX_SEGUNDOS} segundos de vídeo e {c.MAX_PESSOAS} pessoas.

**Privacidade**
- Não há reconhecimento facial nem histórico por pessoa.
- Os recortes da cabeça vão **sem desfoque** para a API da Anthropic. O app não os guarda nem mostra, e apaga o vídeo temporário ao terminar.
- As cabeças aparecem desfocadas nas imagens. Alguém muito distante ainda pode escapar do desfoque.

**Dados:** os exemplos são vídeos públicos e encenados. {c.CREDITO}
""")

# ------------------------------------------------------------------ entradas

st.subheader("1. Escolha o vídeo")
col_env, col_ex = st.columns(2, gap="large")
with col_env:
    enviado = st.file_uploader(f"Seu vídeo (até {MAX_MB} MB)", type=["mp4", "mov", "avi", "mkv", "webm"],
                               key=f"envio_{estado.get('v_envio', 0)}")
with col_ex:
    opcao = st.selectbox("Sem vídeo? Use um caso encenado", list(EXEMPLOS))
    if st.button("Carregar exemplo"):
        try:
            ex = EXEMPLOS[opcao]
            estado.exemplo = {"nome": ex["arquivo"], "dados": baixar_exemplo(ex["arquivo"])}
            estado.inicio, estado.duracao = ex["inicio"], ex["duracao"]
            estado.v_envio = estado.get("v_envio", 0) + 1  # limpa o envio anterior
            st.rerun()
        except OSError:
            st.error("Não consegui baixar o exemplo agora. Tente de novo ou envie um vídeo.")

if enviado:
    estado.pop("exemplo", None)
    nome, dados = Path(enviado.name).name, enviado.getvalue()
elif estado.get("exemplo"):
    nome, dados = estado.exemplo["nome"], estado.exemplo["dados"]
    st.success(f"Exemplo carregado: {nome}. Ajuste o que quiser e clique em Analisar.")
else:
    nome, dados = None, None

st.subheader("2. Ajuste o trecho e as zonas")
estado.setdefault("inicio", 0)
estado.setdefault("duracao", 10)
col_t, col_z = st.columns([1, 2], gap="large")
with col_t:
    inicio = st.number_input("Começar no segundo", min_value=0, max_value=36000, step=1, key="inicio")
    duracao = st.number_input("Quantos segundos analisar", min_value=2, max_value=MAX_SEGUNDOS, step=1, key="duracao")
with col_z:
    linhas_zonas = st.data_editor(
        c.ZONAS_PADRAO, num_rows="dynamic", hide_index=True, width="stretch", key="zonas",
        column_config={"nome": "Zona", "x1": "Esquerda %", "y1": "Topo %", "x2": "Direita %", "y2": "Base %"})
    st.caption("Retângulos em % da imagem: 0 é a borda esquerda ou o topo; 100, a direita ou a base.")

autorizado = True
if enviado:
    autorizado = st.checkbox("Tenho autorização para usar este vídeo e sei que recortes sem desfoque "
                             "serão enviados à API da Anthropic.")
if st.button("Analisar", type="primary", disabled=not (dados and autorizado)):
    try:
        zonas_validas = c.validar_zonas(linhas_zonas)
        if not zonas_validas:
            raise c.ErroCapacete("Defina pelo menos uma zona.")
        rodar(dados, nome, inicio, duracao, zonas_validas)
    except c.ErroCapacete as e:
        st.error(str(e))

salvos = c.listar_exemplos()
if salvos:
    with st.popover("Ver um resultado salvo, sem rodar a IA"):
        qual = st.selectbox("Resultado", salvos)
        if st.button("Abrir resultado"):
            estado.r, estado.origem = c.carregar_exemplo(qual), f"salvo_{qual}"
            st.rerun()

# ------------------------------------------------------------------ resultado

r = estado.get("r")
if not r:
    st.stop()

ind, info, ao_vivo = r["indicadores"], r["info"], estado.origem == "analise"
st.divider()
st.subheader(f"Resultado: {info['nome']}" + ("" if ao_vivo else " (salvo)"))
for a in r["avisos"]:
    st.warning(a)

for col, (rotulo, valor) in zip(st.columns(6), [
    ("Com capacete", ind["com"]), ("Sem capacete", ind["sem"]), ("Verificar", ind["verificar"]),
    ("Adesão", c.pct(ind["adesao"])), ("Máx. ao mesmo tempo", ind["maximo_simultaneo"]),
    ("Custo (US$)", f"{r['custo']['usd']:.4f}")]):
    col.metric(rotulo, valor)
st.caption(f"Adesão = com / (com + sem); \"verificar\" fica fora. "
           f"Tempo: {r['tempo_s']:.0f} s para {info['duracao']:.0f} s de vídeo. "
           f"{r['custo']['chamadas']} chamadas ao {c.MODELO_IA}.")

esq, dir_ = st.columns([3, 2], gap="large")
with esq:
    st.markdown("#### Quadros")
    if r["quadros"]:
        n = len(r["quadros"])
        inicial = next((i for i, q in enumerate(r["quadros"]) if q["principal"]), 0) + 1
        i = st.slider("Quadro", 1, n, inicial, key=f"q_{estado.origem}_{estado.get('rodada')}") if n > 1 else 1
        ver_zonas = st.toggle("Mostrar zonas", value=True)
        q = r["quadros"][i - 1]
        st.image(c.desenhar_zonas(q["img"], r["zonas"]) if ver_zonas else q["img"],
                 caption=f"Momento {mmss(q['t'])}. Verde: com. Vermelho: sem. Cinza: verificar. "
                         "Cabeças desfocadas.", width="stretch")
    else:
        st.info("Nenhuma pessoa apareceu por 1 segundo ou mais neste trecho.")
    st.markdown("#### Momentos com alguém sem capacete")
    st.write(", ".join(f"{mmss(a)} a {mmss(b)}" for a, b in ind["momentos_sem"]) or "Nenhum.")

with dir_:
    st.markdown("#### Ações sugeridas")
    d = r["diagnostico"]
    if d["amostra_pequena"]:
        st.warning(f"Amostra pequena: menos de {c.AMOSTRA_PEQUENA} pessoas. Não generalize os números.")
    st.write(d["leitura"])
    for a in d["acoes"]:
        st.markdown(f"- **{a['tipo'].capitalize()}** ({a['onde']}): {a['acao']}")
    st.markdown("#### Adesão por zona")
    st.dataframe([{"Zona": z["zona"], "Adesão": c.pct(z["adesao"]), "Com": z["com"], "Sem": z["sem"],
                   "Verificar": z["verificar"]} for z in r["por_zona"]], hide_index=True, width="stretch")
    st.caption("A zona é definida pelos pés. Quem passa por várias zonas conta em cada uma.")

st.markdown("#### Teste com a sua contagem")
if ao_vivo:
    with st.expander("Comparar com o que você contou (opcional, sem custo)"):
        st.caption("Uma linha por pessoa que apareceu por 1 segundo ou mais. Posição: 0 é a borda esquerda, 100 a direita.")
        linhas = st.data_editor(
            [{"segundo": None, "posicao": None, "classe": None, "bone": False}], num_rows="dynamic",
            hide_index=True, width="stretch", key=f"gab_{estado.get('rodada')}",
            column_config={
                "segundo": st.column_config.NumberColumn("Segundo do vídeo", min_value=0),
                "posicao": st.column_config.NumberColumn("Posição (0 a 100)", min_value=0, max_value=100),
                "classe": st.column_config.SelectboxColumn("Capacete", options=["com", "sem"]),
                "bone": st.column_config.CheckboxColumn("Usa boné")})
        if st.button("Comparar"):
            try:
                r["teste"] = c.testar(info, r["pessoas"], (c.ler_linhas_gabarito(linhas), False))
            except c.ErroCapacete as e:
                st.error(str(e))
t = r["teste"]
if t:
    if t["provisorio"]:
        st.caption("Contagem de referência feita pelo Claude e não conferida.")
    st.dataframe([{"Medida": a, "Resultado": b} for a, b in c.linhas_teste(t)], hide_index=True, width="stretch")

img, nome_png = c.montar_evidencia(r)
buffer = io.BytesIO()
img.save(buffer, "PNG")
st.download_button("Baixar evidência em PNG", buffer.getvalue(), nome_png, "image/png")
